"""
Priority 1 (Roadmap §4.1): Frozen `Prithvi-EO-2.0` spatiotemporal embeddings ->
fold-internal PCA (`<= 32` components) + regularized `to_scale` `LightGBM`
on the exact same fixed 5 dev tile folds (`250 km` buffer, zero `IND`/unseen test leakage,
zero coordinate/temporal metadata leakage).

Key invariants:
  - Uses ONLY the 6 Sentinel-2 L2A bands shared with HLS (`B2, B3, B4, B8A, B11, B12`).
  - Passes strictly causal frames (`<= day_i`) with `temporal_coords=None, location_coords=None`.
  - Fits standardization & PCA strictly on each fold's `train_idx` cells (never scoring fold).
  - Evaluates paired by whole `tile_ids` against the 112-feature S2 `LightGBM` baseline across
    both `physical` and `to_scale` spaces.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from phase0.splits import assert_no_crutch_features
from worldnet.architecture import GASES, HORIZONS_DAYS, from_scale, to_scale
from worldnet.cv import _even_place_rows, _extract_lgbm_cell_matrix, worldnet_lgbm_feature_names

# Band indices in WB18 matching Prithvi-EO-2.0 HLS bands [BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2]
PRITHVI_L2A_INDICES: tuple[int, ...] = (1, 2, 3, 8, 10, 11)
DEFAULT_PRITHVI_REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"


def select_causal_prithvi_frames(
    days: np.ndarray,
    place: np.ndarray,
    scene_valid: np.ndarray,
    num_frames: int = 4,
    lookback_days: int = 365,
) -> np.ndarray:
    """
    For each scene index `i`, return `num_frames` strictly causal indices sorted oldest->newest
    ending at `i` (spaced over the prior `lookback_days`, padding with oldest valid if `< num_frames`).
    Never selects any `j` from a different `place` or strictly future date (`days[j] > days[i]`).
    """
    n = len(days)
    out = np.empty((n, num_frames), dtype=np.int64)
    by_place: dict[int, np.ndarray] = {}
    for p in np.unique(place):
        idx_p = np.where(place == p)[0]
        idx_p = idx_p[np.argsort(days[idx_p])]
        by_place[int(p)] = idx_p

    for p, idx_p in by_place.items():
        d_p = days[idx_p]
        ok_p = scene_valid[idx_p]
        # Convert YYYYMMDD -> integer days since epoch for spacing
        dt_p = np.array([np.datetime64(f"{str(q)[:4]}-{str(q)[4:6]}-{str(q)[6:8]}") for q in d_p])
        for pos, gi in enumerate(idx_p):
            # Strict causal pool: earlier scenes in same tile that are clear, plus current scene gi
            hist = [
                int(idx_p[j])
                for j in range(pos)
                if ok_p[j] and 0 < int((dt_p[pos] - dt_p[j]).astype(int)) <= int(lookback_days)
            ]
            # Pick up to (num_frames - 1) evenly spaced historical scenes + current gi last
            if num_frames == 1:
                chosen = [int(gi)]
            elif len(hist) >= num_frames - 1:
                pick_idx = np.unique(np.linspace(0, len(hist) - 1, num_frames - 1).round().astype(int))
                chosen = [hist[k] for k in pick_idx.tolist()] + [int(gi)]
                while len(chosen) < num_frames:
                    chosen = [chosen[0]] + chosen
            else:
                pad_src = hist[0] if hist else int(gi)
                chosen = [pad_src] * (num_frames - 1 - len(hist)) + hist + [int(gi)]
            out[gi] = chosen[-num_frames:]
    return out


def load_prithvi_backbone_hf(
    repo_id: str = DEFAULT_PRITHVI_REPO,
    num_frames: int = 4,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Load frozen non-TL `Prithvi-EO-2.0` MAE encoder directly from Hugging Face Hub
    (`config.json` + `prithvi_mae.py` + checkpoint `.pt`) with zero location/time metadata inputs.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id)
    cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json")
    mae_path = hf_hub_download(repo_id=repo_id, filename="prithvi_mae.py")
    pt_candidates = [f for f in files if f.endswith(".pt") or f.endswith(".pth") or f.endswith(".safetensors")]
    if not pt_candidates:
        raise RuntimeError(f"No weight checkpoint found in HuggingFace repo {repo_id}: {files}")
    ckpt_name = next((f for f in pt_candidates if f.endswith(".pt")), pt_candidates[0])
    ckpt_path = hf_hub_download(repo_id=repo_id, filename=ckpt_name)

    with open(cfg_path, encoding="utf-8") as fh:
        cfg_raw = json.load(fh)
    # Handle either top-level or nested `pretrained_cfg` layout in HF config.json
    p_cfg = cfg_raw.get("pretrained_cfg", cfg_raw)

    mae_dir = str(Path(mae_path).parent)
    if mae_dir not in sys.path:
        sys.path.insert(0, mae_dir)
    spec = importlib.util.spec_from_file_location("hf_prithvi_mae", mae_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model_kwargs = {
        k: p_cfg[k]
        for k in (
            "img_size", "patch_size", "num_frames", "in_chans", "embed_dim",
            "depth", "num_heads", "decoder_embed_dim", "decoder_depth",
            "decoder_num_heads", "mlp_ratio", "coords_encoding", "coords_scale_learn",
        )
        if k in p_cfg
    }
    model_kwargs["num_frames"] = int(num_frames)
    model_kwargs["coords_encoding"] = []  # enforce ZERO lat/lon or temporal coordinate injection

    prithvi = mod.PrithviMAE(**model_kwargs)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Filter positional embedding if num_frames differs, using Prithvi's own loader or interpolate
    for k_drop in ("encoder.pos_embed", "decoder.decoder_pos_embed"):
        if k_drop in state and hasattr(prithvi, "encoder") and state[k_drop].shape != prithvi.state_dict()[k_drop].shape:
            state.pop(k_drop, None)
    # Drop any coordinate encoding weights in non-TL / coord-disabled mode
    state = {k: v for k, v in state.items() if "temporal_embed" not in k and "location_embed" not in k}
    prithvi.load_state_dict(state, strict=False)
    prithvi.eval()
    for p in prithvi.parameters():
        p.requires_grad_(False)
    prithvi.to(device)

    mean = np.asarray(p_cfg.get("mean", [775.0, 1081.0, 1229.0, 2497.0, 2204.0, 1611.0]), dtype=np.float32)
    std = np.asarray(p_cfg.get("std", [1282.0, 1270.0, 1399.0, 1368.0, 1292.0, 1155.0]), dtype=np.float32)
    meta = {
        "repo_id": repo_id,
        "ckpt_name": ckpt_name,
        "img_size": int(p_cfg.get("img_size", 224)),
        "patch_size": int(p_cfg.get("patch_size", [1, 16, 16])[-1] if isinstance(p_cfg.get("patch_size"), list) else p_cfg.get("patch_size", 16)),
        "embed_dim": int(p_cfg.get("embed_dim", 1024)),
        "mean": mean,
        "std": std,
    }
    return prithvi, meta


def extract_prithvi_grid_embeddings(
    ds: dict[str, Any],
    backbone: nn.Module,
    meta: dict[str, Any],
    num_frames: int = 4,
    batch_size: int = 16,
    device: str = "cpu",
    use_amp: bool = True,
) -> np.ndarray:
    """
    Extract frozen spatial embeddings `(N_scenes, D, 20, 20)` in `float16` for every scene in `ds`,
    using strictly causal frames `select_causal_prithvi_frames` and ZERO coordinate metadata.
    """
    N = len(ds["X"])
    scene_valid = (ds["C"] > 0).mean(axis=(1, 2)) >= 0.25
    frame_idx = select_causal_prithvi_frames(ds["days"], ds["place"], scene_valid, num_frames=num_frames)

    img_size = int(meta.get("img_size", 224))
    patch_sz = int(meta.get("patch_size", 16))
    grid_hw = img_size // patch_sz
    mean_t = torch.tensor(meta["mean"], dtype=torch.float32, device=device).view(1, 6, 1, 1, 1)
    std_t = torch.tensor(meta["std"], dtype=torch.float32, device=device).view(1, 6, 1, 1, 1).clamp(min=1e-3)

    dev = torch.device(device)
    amp_ok = bool(dev.type == "cuda" and use_amp)
    idx6 = list(PRITHVI_L2A_INDICES)

    out_emb: np.ndarray | None = None
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            f_sub = frame_idx[start:end]  # (B, T)
            B = end - start
            # Gather (B, T, 6, 80, 80) -> bilinear to (B, 6, T, img_size, img_size)
            x_raw = ds["X"][f_sub.reshape(-1)][:, idx6].astype(np.float32)  # (B*T, 6, 80, 80)
            x_t = torch.from_numpy(x_raw).to(dev, non_blocking=True)
            x_up = F.interpolate(x_t, size=(img_size, img_size), mode="bilinear", align_corners=False)
            x_5d = x_up.view(B, num_frames, 6, img_size, img_size).permute(0, 2, 1, 3, 4).contiguous()
            x_norm = (x_5d - mean_t) / std_t

            with torch.amp.autocast("cuda", enabled=amp_ok):
                feats = backbone.forward_features(x_norm, temporal_coords=None, location_coords=None)
            toks = feats[-1] if isinstance(feats, (list, tuple)) else feats
            # Strip CLS token (index 0) -> (B, T * grid_hw * grid_hw, D)
            n_expected = num_frames * grid_hw * grid_hw
            patch_toks = toks[:, -n_expected:, :]  # safe whether CLS is included or not
            D = patch_toks.shape[-1]
            # Pool across T causal frames (last frame weighted equally or mean over causal window) -> (B, D, grid_hw, grid_hw)
            spatial = patch_toks.view(B, num_frames, grid_hw, grid_hw, D).mean(dim=1).permute(0, 3, 1, 2).float()
            grid_20 = F.interpolate(spatial, size=(20, 20), mode="bilinear", align_corners=False).cpu().numpy().astype(np.float16)

            if out_emb is None:
                out_emb = np.empty((N, D, 20, 20), dtype=np.float16)
            out_emb[start:end] = grid_20

    assert out_emb is not None
    return out_emb


def _fit_fold_pca(
    emb_tr: np.ndarray,
    n_components: int,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean standardization + SVD PCA strictly on `emb_tr` (`(N_rows, D)`); returns `(mean, std, V_k)`."""
    n_fit = min(len(emb_tr), 50_000)
    rng = np.random.default_rng(seed)
    sub = emb_tr[rng.choice(len(emb_tr), size=n_fit, replace=False)] if len(emb_tr) > n_fit else emb_tr
    X64 = np.nan_to_num(sub.astype(np.float64), nan=0.0)
    mu = X64.mean(axis=0, keepdims=True)
    sd = np.maximum(X64.std(axis=0, keepdims=True), 1e-6)
    Xn = (X64 - mu) / sd
    _, _, vt = np.linalg.svd(Xn, full_matrices=False)
    k = min(int(n_components), vt.shape[0], vt.shape[1])
    return mu.astype(np.float32), sd.astype(np.float32), vt[:k].T.astype(np.float32)


def evaluate_prithvi_priority1_cv(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    emb_grid: np.ndarray,
    pca_components: int = 32,
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Compare `lgbm_s2_only` (112 feats) vs. `lgbm_prithvi_p1` (112 + fold-fit PCA Prithvi feats)
    on the EXACT same 5 fixed dev tile folds, dates, labels, and both `physical` and `to_scale` spaces.
    """
    import lightgbm as lgb

    t0 = time.perf_counter()
    k_pca = min(int(pca_components), int(emb_grid.shape[1]))
    s2_names = worldnet_lgbm_feature_names()
    p1_names = s2_names + [f"prithvi_pca_{i:02d}" for i in range(k_pca)]
    assert_no_crutch_features(p1_names)

    oof_y_phys, oof_y_scal = [], []
    oof_s2_p, oof_s2_s = [], []
    oof_p1_p, oof_p1_s = [], []
    oof_tiles, fold_slices = [], []
    off = 0

    for f_info in kfolds["folds"]:
        f = int(f_info["fold"])
        tr_idx = np.asarray(f_info["train_idx"], dtype=np.int64)
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
        valid_tr = ds["C"][tr_idx] > 0
        valid_va = ds["C"][va_idx] > 0

        X_tr_s2 = np.moveaxis(_extract_lgbm_cell_matrix(ds, tr_idx), 1, -1)[valid_tr]
        X_va_s2 = np.moveaxis(_extract_lgbm_cell_matrix(ds, va_idx), 1, -1)[valid_va]

        E_tr_raw = np.moveaxis(emb_grid[tr_idx], 1, -1)[valid_tr].astype(np.float32)
        E_va_raw = np.moveaxis(emb_grid[va_idx], 1, -1)[valid_va].astype(np.float32)
        mu_e, sd_e, proj_e = _fit_fold_pca(E_tr_raw, n_components=k_pca, seed=seed + f)
        E_tr_pca = ((E_tr_raw - mu_e) / sd_e) @ proj_e
        E_va_pca = ((E_va_raw - mu_e) / sd_e) @ proj_e

        X_tr_p1 = np.concatenate([X_tr_s2, E_tr_pca], axis=1)
        X_va_p1 = np.concatenate([X_va_s2, E_va_pca], axis=1)

        Y_tr_phys = np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]
        Y_va_phys = np.moveaxis(ds["Y"][va_idx], (1, 2), (-2, -1))[valid_va]
        Y_tr_scal = to_scale(Y_tr_phys.astype(np.float64), lib=np)
        Y_va_scal = to_scale(Y_va_phys.astype(np.float64), lib=np)
        place_tr = np.broadcast_to(ds["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        tiles_va = np.broadcast_to(ds["tile_ids"][va_idx][:, None, None], valid_va.shape)[valid_va]

        pred_s2_s = np.full((len(X_va_s2), 6, 3), np.nan, dtype=np.float32)
        pred_p1_s = np.full((len(X_va_s2), 6, 3), np.nan, dtype=np.float32)

        for g_idx in range(3):
            for h_idx in range(6):
                y_col = Y_tr_scal[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_col))[0]
                if len(ok) < 20:
                    continue
                pick = _even_place_rows(place_tr, ok, max_train_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                lo, hi = np.percentile(y_col[pick], (0.2, 99.8))
                y_fit = np.clip(y_col[pick], lo, hi)
                min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                lgb_kw = dict(
                    n_estimators=n_estimators,
                    learning_rate=0.05,
                    num_leaves=47,
                    min_child_samples=min_child,
                    subsample=0.7,
                    subsample_freq=1,
                    colsample_bytree=0.5,
                    reg_lambda=5.0,
                    n_jobs=(1 if os.name == "nt" else 4),
                    random_state=seed + 37 * f + 17 * g_idx + h_idx,
                    verbose=-1,
                )
                m_s2 = lgb.LGBMRegressor(**lgb_kw).fit(X_tr_s2[pick], y_fit)
                m_p1 = lgb.LGBMRegressor(**lgb_kw).fit(X_tr_p1[pick], y_fit)
                pred_s2_s[:, h_idx, g_idx] = m_s2.predict(X_va_s2).astype(np.float32)
                pred_p1_s[:, h_idx, g_idx] = m_p1.predict(X_va_p1).astype(np.float32)

        oof_y_phys.append(Y_va_phys)
        oof_y_scal.append(Y_va_scal.astype(np.float32))
        oof_s2_s.append(pred_s2_s)
        oof_s2_p.append(from_scale(np.clip(pred_s2_s, -12.0, 12.0)).astype(np.float32))
        oof_p1_s.append(pred_p1_s)
        oof_p1_p.append(from_scale(np.clip(pred_p1_s, -12.0, 12.0)).astype(np.float32))
        oof_tiles.append(tiles_va)
        fold_slices.append((f, slice(off, off + len(Y_va_phys))))
        off += len(Y_va_phys)

    y_p = np.concatenate(oof_y_phys, axis=0)
    y_s = np.concatenate(oof_y_scal, axis=0)
    s2_p, s2_s = np.concatenate(oof_s2_p, axis=0), np.concatenate(oof_s2_s, axis=0)
    p1_p, p1_s = np.concatenate(oof_p1_p, axis=0), np.concatenate(oof_p1_s, axis=0)
    t_arr = np.concatenate(oof_tiles, axis=0)

    from worldnet.ablation_step2 import paired_tile_bootstrap_mean6

    mean6_rows = []
    per_lead_rows = []
    for g_idx, g_name in enumerate(GASES):
        m_phys = paired_tile_bootstrap_mean6(y_p[:, :, g_idx], p1_p[:, :, g_idx], s2_p[:, :, g_idx], t_arr, n_boot=n_boot, seed=seed + g_idx)
        m_scal = paired_tile_bootstrap_mean6(y_s[:, :, g_idx], p1_s[:, :, g_idx], s2_s[:, :, g_idx], t_arr, n_boot=n_boot, seed=100 + g_idx)
        pos_f = sum(
            1
            for _, sl in fold_slices
            if np.nanmean([r2_score(y_p[sl, k, g_idx], p1_p[sl, k, g_idx]) for k in range(6)])
            > np.nanmean([r2_score(y_p[sl, k, g_idx], s2_p[sl, k, g_idx]) for k in range(6)])
        )
        mean6_rows.append(
            {
                "gas": g_name,
                "s2_lgbm_mean6_phys": round(m_phys["ref_mean_r2"], 4),
                "prithvi_p1_mean6_phys": round(m_phys["mean_r2"], 4),
                "delta_mean6_phys": round(m_phys["delta_mean_r2"], 4),
                "delta_lo_phys": round(m_phys["delta_lo"], 4),
                "delta_hi_phys": round(m_phys["delta_hi"], 4),
                "s2_lgbm_mean6_toscale": round(m_scal["ref_mean_r2"], 4),
                "prithvi_p1_mean6_toscale": round(m_scal["mean_r2"], 4),
                "delta_mean6_toscale": round(m_scal["delta_mean_r2"], 4),
                "pos_folds_phys": int(pos_f),
            }
        )
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            bp = paired_tile_block_bootstrap(y_p[:, h_idx, g_idx], p1_p[:, h_idx, g_idx], s2_p[:, h_idx, g_idx], t_arr, n_boot=n_boot, seed=seed)
            bs = paired_tile_block_bootstrap(y_s[:, h_idx, g_idx], p1_s[:, h_idx, g_idx], s2_s[:, h_idx, g_idx], t_arr, n_boot=n_boot, seed=seed)
            per_lead_rows.append(
                {
                    "gas": g_name,
                    "lead_days": int(h_days),
                    "s2_lgbm_R2_phys": round(r2_score(y_p[:, h_idx, g_idx], s2_p[:, h_idx, g_idx]), 4),
                    "prithvi_p1_R2_phys": round(r2_score(y_p[:, h_idx, g_idx], p1_p[:, h_idx, g_idx]), 4),
                    "delta_phys": round(bp["delta_r2"], 4),
                    "delta_lo_phys": round(bp["delta_r2_lo"], 4),
                    "delta_hi_phys": round(bp["delta_r2_hi"], 4),
                    "s2_lgbm_R2_toscale": round(r2_score(y_s[:, h_idx, g_idx], s2_s[:, h_idx, g_idx]), 4),
                    "prithvi_p1_R2_toscale": round(r2_score(y_s[:, h_idx, g_idx], p1_s[:, h_idx, g_idx]), 4),
                    "delta_toscale": round(bs["delta_r2"], 4),
                }
            )

    return {
        "mode": "priority1_frozen_prithvi_eo2_lgbm_dev_5fold",
        "pca_components": int(k_pca),
        "raw_embed_dim": int(emb_grid.shape[1]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean6_summary": mean6_rows,
        "per_lead_table": per_lead_rows,
    }
