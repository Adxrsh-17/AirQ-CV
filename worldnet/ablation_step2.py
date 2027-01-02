"""
Step 2 (GPU, approved on 2x T4): Controlled `WorldNet Small` ablations (`8` runs + `LightGBM`
reference row) across the fixed 5 folds by tile (`250 km` buffer, early stopping strictly on
inner training-fold tiles, never the scoring fold).

Variants (all independent single-change ablations vs `baseline`; no combined settings yet):
  1. `baseline`:           widths=(32, 64, 128), lr=1e-3, batch=16, wd=0.05, 18 bands, land_loss=0.5, history=True
  2. `lr_3e4`:             lr=3e-4
  3. `batch_64`:           batch_size=64
  4. `wd_01`:              weight_decay=0.1
  5. `narrow_24_48_96`:    widths=(24, 48, 96)
  6. `no_land_loss`:       land_loss_weight=0.0
  7. `no_history_inputs`:  Hm/Hs/Hd hidden in train & eval
  8. `shared_15_bands`:    Friend's 15 shared bands [B1..B12, T1, T9, T10] (drop T2, T3, T4)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import glob
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Sequence
import numpy as np
import torch

from domain_adapt.coral import coral_loss
from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from phase0.splits import label_cutoff_rule_dict
from worldnet.architecture import (
    BLUE_BAND_INDICES,
    GASES,
    HORIZONS_DAYS,
    LAND_BAND_INDICES,
    N_BANDS_18,
    SMALL_WIDTHS,
    WorldNet,
    from_scale,
    to_scale,
    worldnet_loss,
)
from worldnet.cv import fit_eval_lightgbm_cv
from worldnet.dataset import build_batch, compute_train_stats

SHARED_15_BAND_INDICES: tuple[int, ...] = tuple(range(15))
SHARED_15_FINE_INDICES: tuple[int, ...] = tuple(range(18)) + tuple(18 + i for i in range(6)) + tuple(27 + i for i in range(6))

STEP2_KEEP_REJECT_RULE: dict[str, Any] = {
    "evaluated_metric": "mean_R2_across_all_6_leads (0, 5, 15, 30, 60, 120 d)",
    "description": (
        "KEEP variant iff: (1) all 5 folds complete without failure/NaN, "
        "(2) 6-lead mean R2 improves for NO2 or CO paired by whole tile vs baseline "
        "(95% tile-CI lower bound > 0 OR gain >= +0.015 in >= 4/5 folds), AND "
        "(3) no clear regression on any gas across 6-lead mean R2 "
        "(delta_R2 >= -0.02 and 95% tile-CI lower bound >= -0.05)."
    ),
    "min_gain_if_not_95ci": 0.015,
    "min_positive_folds": 4,
    "max_other_gas_regression": -0.02,
}

STEP2_VARIANTS: list[dict[str, Any]] = [
    {"name": "baseline", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "lr_3e4", "widths": SMALL_WIDTHS, "lr": 3e-4, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "batch_64", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 64, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "wd_01", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.10, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "narrow_24_48_96", "widths": (24, 48, 96), "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "no_land_loss", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.0, "use_history": True, "shared_15_only": False},
    {"name": "no_history_inputs", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": False, "shared_15_only": False},
    {"name": "shared_15_bands", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": True},
]


def estimate_step2_gpu_hours(
    n_variants: int = len(STEP2_VARIANTS),
    n_folds: int = 5,
    expected_epochs_with_early_stop: int = 20,
    sec_per_epoch_small: float = 17.5,
    n_gpus: int = 2,
) -> dict[str, float]:
    """Estimate Step 2 runtime from observed `WorldNet Small` T4 speed (`209.7 s / 12 ep = 17.5 s/ep`)."""
    single_run_s = expected_epochs_with_early_stop * sec_per_epoch_small
    total_device_hours = (n_variants * n_folds * single_run_s) / 3600.0
    wall_hours = total_device_hours / max(1, n_gpus)
    return {
        "n_variants": int(n_variants),
        "n_folds": int(n_folds),
        "total_runs": int(n_variants * n_folds),
        "est_device_gpu_hours": round(total_device_hours, 2),
        "est_wall_hours_2xT4": round(wall_hours, 2),
    }


def paired_tile_bootstrap_mean6(
    y_true_6: np.ndarray,
    y_model_6: np.ndarray,
    y_ref_6: np.ndarray,
    tile_ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, float]:
    """
    Compute mean R2 across all 6 leads (`0, 5, 15, 30, 60, 120` d) for `model` and `ref`,
    plus paired 95% CIs on `mean_R2_model - mean_R2_ref` by resampling whole `tile_ids`.
    """
    u_tiles, inv = np.unique(np.asarray(tile_ids), return_inverse=True)
    n_tiles = len(u_tiles)
    n_leads = y_true_6.shape[1]

    em = np.zeros((n_leads, n_tiles), dtype=np.float64)
    er = np.zeros((n_leads, n_tiles), dtype=np.float64)
    sy = np.zeros((n_leads, n_tiles), dtype=np.float64)
    sy2 = np.zeros((n_leads, n_tiles), dtype=np.float64)
    cnt = np.zeros((n_leads, n_tiles), dtype=np.float64)

    r2_m_leads, r2_r_leads = [], []
    for k in range(n_leads):
        yt, ym, yr = y_true_6[:, k].astype(np.float64), y_model_6[:, k].astype(np.float64), y_ref_6[:, k].astype(np.float64)
        ok = np.isfinite(yt) & np.isfinite(ym) & np.isfinite(yr)
        if not ok.any():
            r2_m_leads.append(float("nan"))
            r2_r_leads.append(float("nan"))
            continue
        iv = inv[ok]
        em[k] = np.bincount(iv, (yt[ok] - ym[ok]) ** 2, minlength=n_tiles)
        er[k] = np.bincount(iv, (yt[ok] - yr[ok]) ** 2, minlength=n_tiles)
        sy[k] = np.bincount(iv, yt[ok], minlength=n_tiles)
        sy2[k] = np.bincount(iv, yt[ok] ** 2, minlength=n_tiles)
        cnt[k] = np.bincount(iv, minlength=n_tiles)

        tot_n = max(float(cnt[k].sum()), 1.0)
        sst = max(float(sy2[k].sum() - (sy[k].sum() ** 2) / tot_n), 1e-18)
        r2_m_leads.append(float(1.0 - em[k].sum() / sst))
        r2_r_leads.append(float(1.0 - er[k].sum() / sst))

    mean_m = float(np.nanmean(r2_m_leads))
    mean_r = float(np.nanmean(r2_r_leads))
    delta_pt = float(mean_m - mean_r)

    if n_tiles < 2:
        return {"mean_r2": mean_m, "ref_mean_r2": mean_r, "delta_mean_r2": delta_pt, "delta_lo": delta_pt, "delta_hi": delta_pt}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tiles, size=(n_boot, n_tiles))  # (B, n_tiles)
    deltas_b = []
    for k in range(n_leads):
        if cnt[k].sum() == 0:
            continue
        em_b = em[k][idx].sum(axis=1)
        er_b = er[k][idx].sum(axis=1)
        sy_b = sy[k][idx].sum(axis=1)
        sy2_b = sy2[k][idx].sum(axis=1)
        n_b = np.maximum(cnt[k][idx].sum(axis=1), 1.0)
        sst_b = np.maximum(sy2_b - (sy_b ** 2) / n_b, 1e-18)
        deltas_b.append((er_b - em_b) / sst_b)

    delta_mean_b = np.mean(np.stack(deltas_b, axis=0), axis=0)
    return {
        "mean_r2": mean_m,
        "ref_mean_r2": mean_r,
        "delta_mean_r2": delta_pt,
        "delta_lo": float(np.percentile(delta_mean_b, 2.5)),
        "delta_hi": float(np.percentile(delta_mean_b, 97.5)),
    }


def _slice_batch_bands(
    b: dict[str, torch.Tensor],
    st: dict[str, torch.Tensor],
    shared_15_only: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not shared_15_only:
        return b, st
    idx15 = list(SHARED_15_BAND_INDICES)
    f30 = list(SHARED_15_FINE_INDICES)
    b_sub = dict(b)
    for k in ("x", "cell", "S", "Hm", "Hs", "Hd"):
        b_sub[k] = b[k][:, idx15]
    b_sub["F"] = b["F"][:, f30]
    st_sub = dict(st)
    for k in ("xm", "xs", "sm", "ss", "hm", "hs"):
        st_sub[k] = st[k][:, idx15]
    st_sub["fm"] = st["fm"][:, f30]
    st_sub["fs"] = st["fs"][:, f30]
    return b_sub, st_sub


def _seed_input_checkpoints(ckpt_dir: Path) -> int:
    """Disabled per Fix 4: never reuse old checkpoints from `/kaggle/input`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return 0


def current_git_commit() -> str:
    """Return current git HEAD SHA for strict checkpoint provenance."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        if sha:
            return sha
    except Exception:
        pass
    return str(os.environ.get("AIRQ_COMMIT_HASH", "unknown"))


def build_checkpoint_signature(
    fold_info: dict[str, Any],
    variant: dict[str, Any],
    scale_name: str,
    label_rule: dict[str, Any],
    commit_hash: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "variant": str(variant["name"]),
        "scale_name": str(scale_name),
        "fold": int(fold_info["fold"]),
        "train_tile_ids": sorted(str(t) for t in fold_info.get("train_tiles", ())),
        "early_tile_ids": sorted(str(t) for t in fold_info.get("early_tiles", ())),
        "val_tile_ids": sorted(str(t) for t in fold_info.get("val_tiles", ())),
        "label_rule": dict(label_rule),
        "commit_hash": str(commit_hash),
        "seed": int(seed),
    }


def load_verified_checkpoint(ckpt_path: Path, expected_sig: dict[str, Any]) -> dict[str, Any]:
    """Load checkpoint iff all signature fields (tiles, fold, label rule, commit) match exactly."""
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not saved.get("completed"):
        raise RuntimeError(f"Checkpoint {ckpt_path} is incomplete; refusing to load.")
    sig = saved.get("checkpoint_signature")
    if not isinstance(sig, dict):
        raise RuntimeError(f"Checkpoint {ckpt_path} lacks mandatory checkpoint_signature; refusing to load legacy checkpoint.")
    for k, exp_v in expected_sig.items():
        if k not in sig or sig[k] != exp_v:
            raise RuntimeError(
                f"Checkpoint signature mismatch at {ckpt_path} for '{k}': "
                f"saved={sig.get(k)!r} != expected={exp_v!r}"
            )
    return saved


def _extract_valid_v_cells(v_map: torch.Tensor, clear_mask: torch.Tensor, max_cells: int = 1024) -> torch.Tensor:
    """Gather `(N_valid, C)` cell feature vectors where `clear > 0` for fp32 CORAL covariance."""
    ok = clear_mask[:, 0] > 0.0
    feats = v_map.permute(0, 2, 3, 1)[ok]
    if len(feats) > max_cells:
        step = max(1, len(feats) // max_cells)
        feats = feats[::step][:max_cells]
    return feats


def _run_one_fold_variant(
    ds: dict[str, Any],
    fold_info: dict[str, Any],
    variant: dict[str, Any],
    epochs: int,
    patience: int,
    checkpoint_dir: Path,
    device: str,
    seed: int,
    scale_name: str = "default",
    label_rule: dict[str, Any] | None = None,
    commit_hash: str | None = None,
    label_cutoff_date: dt.date | None = dt.date(2024, 12, 31),
) -> dict[str, Any]:
    f = int(fold_info["fold"])
    vname = str(variant["name"])
    eff_rule = dict(label_rule) if label_rule is not None else (label_cutoff_rule_dict(label_cutoff_date) if label_cutoff_date is not None else {"cutoff_date": "none"})
    eff_commit = str(commit_hash) if commit_hash is not None else current_git_commit()
    expected_sig = build_checkpoint_signature(
        fold_info=fold_info,
        variant=variant,
        scale_name=scale_name,
        label_rule=eff_rule,
        commit_hash=eff_commit,
        seed=seed,
    )
    ckpt_path = checkpoint_dir / f"{vname}_fold{f}.pt"
    if ckpt_path.exists():
        return load_verified_checkpoint(ckpt_path, expected_sig)

    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.manual_seed(seed + f)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True

    tr_idx = np.asarray(fold_info["train_idx"], dtype=np.int64)
    es_idx = np.asarray(fold_info["early_idx"], dtype=np.int64)
    va_idx = np.asarray(fold_info["val_idx"], dtype=np.int64)

    shared_15 = bool(variant["shared_15_only"])
    n_b = 15 if shared_15 else N_BANDS_18
    n_f = 30 if shared_15 else 36
    model = WorldNet(n_bands=n_b, land_idx=LAND_BAND_INDICES, n_fine_full=n_f, n_fine_land=18, widths=variant["widths"]).to(dev)
    avg = WorldNet(n_bands=n_b, land_idx=LAND_BAND_INDICES, n_fine_full=n_f, n_fine_land=18, widths=variant["widths"]).to(dev)
    avg.load_state_dict(model.state_dict())
    avg.eval()

    st_full = compute_train_stats(ds, tr_idx, dev, label_cutoff_date=label_cutoff_date)
    dummy = {k: torch.empty(1, 36 if k == "F" else 18) for k in ("x", "cell", "S", "Hm", "Hs", "Hd", "F")}
    _, st_loss = _slice_batch_bands(dummy, st_full, shared_15)

    bs = int(variant["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(variant["lr"]), weight_decay=float(variant["weight_decay"]))
    steps_per_epoch = max(1, (len(tr_idx) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(variant["lr"]), epochs=max(1, epochs), steps_per_epoch=steps_per_epoch, pct_start=0.15)
    amp_enabled = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if dev.type == "cuda" else None

    best_es_mse = float("inf")
    best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
    best_ep = 0
    no_improve = 0
    global_step = 0
    use_hist = bool(variant["use_history"])
    lw = float(variant["land_loss_weight"])
    coral_w = float(variant.get("coral_weight", 0.0))
    history: list[dict[str, float]] = []

    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + 1000 * f + 37 * ep)
        perm = rng.permutation(tr_idx)
        ep_loss, n_b_ep = 0.0, 0

        for start in range(0, len(perm), bs):
            sub = perm[start : start + bs]
            hp = np.ones(len(sub), dtype=bool) if not use_hist else (rng.random(len(sub)) < 0.30)
            opt.zero_grad(set_to_none=True)
            chunks = 1
            while True:
                try:
                    for sc, hpc in zip(np.array_split(sub, chunks), np.array_split(hp, chunks)):
                        b_raw, y_t = build_batch(ds, sc, st_full, dev, train=True, rng=rng, hide_past=hpc, label_cutoff_date=label_cutoff_date)
                        b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)
                        t_sub = (
                            rng.choice(va_idx, size=min(len(sc), len(va_idx)), replace=False)
                            if (coral_w > 0.0 and len(va_idx) > 0)
                            else None
                        )
                        if t_sub is not None:
                            hp_t = np.ones(len(t_sub), dtype=bool) if not use_hist else None
                            b_t_raw, _unused_y = build_batch(ds, t_sub, st_full, dev, train=False, hide_past=hp_t)
                            b_t_in, _ = _slice_batch_bands(b_t_raw, st_full, shared_15)
                        with torch.amp.autocast("cuda", enabled=amp_enabled):
                            if t_sub is not None:
                                out, v_s = model(b_in, return_v=True)
                                _, v_t = model.encode_branches(b_t_in)
                            else:
                                out = model(b_in)
                                v_s = v_t = None
                            loss, _ = worldnet_loss(out, y_t, b_in, st_loss, land_loss_weight=lw)
                            if coral_w > 0.0 and v_s is not None and v_t is not None:
                                fs = _extract_valid_v_cells(v_s, b_in["clear"])
                                ft = _extract_valid_v_cells(v_t, b_t_in["clear"])
                                if len(fs) >= 8 and len(ft) >= 8:
                                    loss = loss + coral_w * coral_loss(fs.float(), ft.float(), ridge=1e-4)
                            loss_s = loss / float(chunks)
                        if scaler is not None:
                            scaler.scale(loss_s).backward()
                        else:
                            loss_s.backward()
                        ep_loss += float(loss.detach().cpu()) / float(chunks)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    chunks *= 2
                    if chunks > len(sub):
                        raise

            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            n_b_ep += 1
            global_step += 1
            decay = min(0.995, float(global_step) / float(global_step + 10))
            with torch.no_grad():
                for p_a, p_s in zip(avg.parameters(), model.parameters()):
                    p_a.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)
                for b_a, b_s in zip(avg.buffers(), model.buffers()):
                    b_a.data.copy_(b_s.data)

        tr_loss_ep = ep_loss / max(1, n_b_ep)
        if not np.isfinite(tr_loss_ep):
            raise RuntimeError(f"Non-finite training loss at epoch {ep + 1}: {tr_loss_ep}")

        es_mse = float("nan")
        if len(es_idx) > 0:
            avg.eval()
            s_val, n_val = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(es_idx), bs):
                    sub = es_idx[start : start + bs]
                    hp = np.ones(len(sub), dtype=bool) if not use_hist else None
                    b_raw, y_v = build_batch(ds, sub, st_full, dev, train=False, hide_past=hp, label_cutoff_date=label_cutoff_date)
                    b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        out_v = avg(b_in)
                        _, mv = worldnet_loss(out_v, y_v, b_in, st_loss, land_loss_weight=lw)
                    s_val += float(mv.cpu()) * len(sub)
                    n_val += len(sub)
            es_mse = s_val / max(1, n_val)
            history.append({"epoch": ep + 1, "train_loss": round(tr_loss_ep, 4), "early_stop_norm_mse": round(es_mse, 4)})
            if es_mse < best_es_mse - 1e-4:
                best_es_mse = es_mse
                best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
                best_ep = ep + 1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        else:
            history.append({"epoch": ep + 1, "train_loss": round(tr_loss_ep, 4), "early_stop_norm_mse": None})
            best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
            best_ep = ep + 1

    avg.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    pred_phys_cells, pred_scal_cells, sigma_scal_cells = predict_fold_cells(
        ds=ds,
        tr_idx=tr_idx,
        eval_idx=va_idx,
        state_dict=best_state,
        variant=variant,
        device=str(dev),
        batch_size=max(bs, 24),
        probe="total",
        seed=seed + f,
        st_full=st_full,
        loaded_model=avg,
    )
    result = {
        "completed": True,
        "checkpoint_signature": expected_sig,
        "variant": vname,
        "scale_name": scale_name,
        "fold": f,
        "best_epoch": int(best_ep),
        "best_early_stop_norm_mse": float(best_es_mse),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
        "pred_phys_cells": pred_phys_cells,
        "pred_scal_cells": pred_scal_cells,
        "pred_sigma_scal_cells": sigma_scal_cells,
        "state_dict": best_state,
    }
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(result, ckpt_path)
    return result


def predict_fold_cells(
    ds: dict[str, Any],
    tr_idx: np.ndarray,
    eval_idx: np.ndarray,
    state_dict: dict[str, torch.Tensor],
    variant: dict[str, Any],
    device: str = "cpu",
    batch_size: int = 24,
    probe: str = "total",
    seed: int = 2026,
    st_full: dict[str, torch.Tensor] | None = None,
    loaded_model: WorldNet | None = None,
    label_cutoff_date: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict cell-level `(pred_phys, pred_scal, sigma_scal)` over `eval_idx[C > 0]` for any fold
    `state_dict`, supporting shortcut/spectral probes (`total`, `land_only`, `no_past_images`,
    `other_date`, `blue_other_date`, `other_place`, `no_sun`).
    """
    dev = torch.device(device)
    shared_15 = bool(variant.get("shared_15_only", False))
    use_hist = bool(variant.get("use_history", True))
    if st_full is None:
        st_full = compute_train_stats(ds, tr_idx, dev, label_cutoff_date=label_cutoff_date)
    dummy = {k: torch.empty(1, 36 if k == "F" else 18) for k in ("x", "cell", "S", "Hm", "Hs", "Hd", "F")}
    _, st_loss = _slice_batch_bands(dummy, st_full, shared_15)

    if loaded_model is None:
        n_b = 15 if shared_15 else N_BANDS_18
        n_f = 30 if shared_15 else 36
        model = WorldNet(n_bands=n_b, land_idx=LAND_BAND_INDICES, n_fine_full=n_f, n_fine_land=18, widths=variant["widths"]).to(dev)
        model.load_state_dict({k: v.to(dev) for k, v in state_dict.items()})
    else:
        model = loaded_model
    model.eval()

    n_ev = len(eval_idx)
    rng = np.random.default_rng(seed + 777)
    places = ds["place"][eval_idx]
    perm_same = eval_idx.copy()
    perm_other_place = rng.permutation(eval_idx)
    if probe in ("other_date", "blue_other_date"):
        for p_u in np.unique(places):
            pos = np.where(places == p_u)[0]
            if len(pos) > 1:
                for i_pos in pos:
                    cand = pos[pos != i_pos]
                    perm_same[i_pos] = eval_idx[int(rng.choice(cand))]
    elif probe == "other_place" and len(np.unique(places)) > 1:
        for i in range(n_ev):
            if ds["place"][perm_other_place[i]] == places[i]:
                cand = np.where(places != places[i])[0]
                if len(cand) > 0:
                    perm_other_place[i] = eval_idx[int(rng.choice(cand))]

    pred_scaled = np.empty((n_ev, 6, 3, 20, 20), dtype=np.float32)
    sigma_scaled = np.empty((n_ev, 6, 3, 20, 20), dtype=np.float32)
    blue_idx = [b for b in BLUE_BAND_INDICES if b < (15 if shared_15 else N_BANDS_18)]

    with torch.no_grad():
        for start in range(0, n_ev, batch_size):
            end = min(n_ev, start + batch_size)
            sub = eval_idx[start:end]
            hp = np.ones(len(sub), dtype=bool) if ((not use_hist) or probe == "no_past_images") else None
            b_raw, _ = build_batch(ds, sub, st_full, dev, train=False, hide_past=hp)
            b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)

            if probe == "other_date":
                b_sw_raw, _ = build_batch(ds, perm_same[start:end], st_full, dev, train=False, hide_past=hp)
                b_sw, _ = _slice_batch_bands(b_sw_raw, st_full, shared_15)
                b_in = {k: (b_sw[k] if k in ("x", "m", "cell", "S", "clear", "wt") else b_in[k]) for k in b_in}
                b_in["Hd"] = (b_in["cell"] - b_in["Hm"]).clamp(-8.0, 8.0) * b_in["hok"] * (b_in["clear"] > 0).float()
            elif probe == "blue_other_date":
                b_sw_raw, _ = build_batch(ds, perm_same[start:end], st_full, dev, train=False, hide_past=hp)
                b_sw, _ = _slice_batch_bands(b_sw_raw, st_full, shared_15)
                b_in = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in b_in.items()}
                for key in ("x", "cell", "S", "Hm", "Hs"):
                    b_in[key][:, blue_idx] = b_sw[key][:, blue_idx]
                b_in["Hd"] = (b_in["cell"] - b_in["Hm"]).clamp(-8.0, 8.0) * b_in["hok"] * (b_in["clear"] > 0).float()
            elif probe == "other_place":
                b_pl_raw, _ = build_batch(ds, perm_other_place[start:end], st_full, dev, train=False, hide_past=hp)
                b_pl, _ = _slice_batch_bands(b_pl_raw, st_full, shared_15)
                b_pl["sun"] = b_in["sun"]
                b_in = b_pl
            elif probe == "no_sun":
                b_in = dict(b_in)
                b_in["sun"] = torch.zeros_like(b_in["sun"])

            y_land, y_total, lv = model(b_in)
            out_va = y_land.float() if probe == "land_only" else y_total.float()
            pred_scaled[start:end] = (out_va * st_loss["ys"] + st_loss["ym"]).clamp(-12.0, 12.0).cpu().numpy()
            sig_norm = torch.exp(0.5 * lv.float().clamp(-6.0, 4.0))
            sigma_scaled[start:end] = (sig_norm * st_loss["ys"]).cpu().numpy()

    valid_va = ds["C"][eval_idx] > 0
    pred_scal_cells = np.moveaxis(pred_scaled, (1, 2), (-2, -1))[valid_va]
    sigma_scal_cells = np.moveaxis(sigma_scaled, (1, 2), (-2, -1))[valid_va]
    pred_phys_cells = from_scale(pred_scal_cells).astype(np.float32)
    return pred_phys_cells, pred_scal_cells, sigma_scal_cells


def run_step2_ablations(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    out_dir: str | Path,
    variants: Sequence[dict[str, Any]] = STEP2_VARIANTS,
    epochs: int = 30,
    patience: int = 6,
    max_lgbm_rows: int = 300_000,
    lgbm_estimators: int = 250,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
    include_lightgbm: bool = True,
) -> dict[str, Any]:
    """
    Run Step 2 `WorldNet Small` ablations + regularized `LightGBM` across the exact same
    5 fixed dev tile folds, applying Keep/Reject on the **6-lead mean R2** (paired by tile)
    while also reporting every individual lead (`0, 5, 15, 30, 60, 120` d) in BOTH physical
    and `to_scale` spaces.
    """
    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints_step2"
    n_seeded = _seed_input_checkpoints(ckpt_dir)
    n_gpus = 0 if (cpu_only or not torch.cuda.is_available()) else torch.cuda.device_count()

    # Ensure `baseline` is always included so paired comparisons vs baseline work cleanly
    variant_list = list(variants)
    if not any(v["name"] == "baseline" for v in variant_list):
        variant_list = [STEP2_VARIANTS[0]] + variant_list

    # Precompute OOF target ground-truth & tile_ids in fold order
    y_phys_list, y_scal_list, tile_list, fold_cell_slices = [], [], [], []
    offset = 0
    for f_info in kfolds["folds"]:
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
        valid_va = ds["C"][va_idx] > 0
        yp = np.moveaxis(ds["Y"][va_idx], (1, 2), (-2, -1))[valid_va]
        ys = to_scale(yp.astype(np.float64), lib=np).astype(np.float32)
        t_va = np.broadcast_to(ds["tile_ids"][va_idx][:, None, None], valid_va.shape)[valid_va]
        y_phys_list.append(yp)
        y_scal_list.append(ys)
        tile_list.append(t_va)
        fold_cell_slices.append((f_info["fold"], slice(offset, offset + len(yp))))
        offset += len(yp)

    y_oof_phys = np.concatenate(y_phys_list, axis=0)
    y_oof_scal = np.concatenate(y_scal_list, axis=0)
    tiles_oof = np.concatenate(tile_list, axis=0)

    # First train/score WorldNet variants
    oof_store: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    total_device_s = 0.0
    baseline_phys = None
    baseline_scal = None

    for var in variant_list:
        vname = str(var["name"])
        t_var0 = time.perf_counter()
        try:
            fold_outputs: dict[int, dict[str, Any]] = {}
            if n_gpus >= 2:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    futs = {
                        ex.submit(_run_one_fold_variant, ds, fi, var, epochs, patience, ckpt_dir, f"cuda:{i % 2}", seed): int(fi["fold"])
                        for i, fi in enumerate(kfolds["folds"])
                    }
                    for fut, f_num in futs.items():
                        fold_outputs[f_num] = fut.result()
            else:
                dev_str = "cuda:0" if n_gpus == 1 else "cpu"
                for fi in kfolds["folds"]:
                    f_num = int(fi["fold"])
                    fold_outputs[f_num] = _run_one_fold_variant(ds, fi, var, epochs, patience, ckpt_dir, dev_str, seed)

            oof_phys = np.concatenate([fold_outputs[fi["fold"]]["pred_phys_cells"] for fi in kfolds["folds"]], axis=0)
            oof_scal = np.concatenate([fold_outputs[fi["fold"]]["pred_scal_cells"] for fi in kfolds["folds"]], axis=0)
            fold_s = sum(float(fold_outputs[fi["fold"]]["elapsed_s"]) for fi in kfolds["folds"])
            total_device_s += fold_s
            mean_ep = float(np.mean([fold_outputs[fi["fold"]]["best_epoch"] for fi in kfolds["folds"]]))
            fold_hist = {
                str(fi["fold"]): {
                    "best_epoch": fold_outputs[fi["fold"]]["best_epoch"],
                    "best_es_mse": fold_outputs[fi["fold"]]["best_early_stop_norm_mse"],
                    "history": fold_outputs[fi["fold"]].get("history", []),
                }
                for fi in kfolds["folds"]
            }
            if vname == "baseline":
                baseline_phys, baseline_scal = oof_phys, oof_scal
            oof_store[vname] = (
                oof_phys,
                oof_scal,
                {"status": "OK", "wall_s": round(time.perf_counter() - t_var0, 2), "device_gpu_s": round(fold_s, 2), "mean_best_epoch": round(mean_ep, 1), "fold_histories": fold_hist},
            )
        except Exception as exc:
            oof_store[vname] = (
                np.empty((0,)),
                np.empty((0,)),
                {"status": f"FAILED: {str(exc)[:200]}", "wall_s": round(time.perf_counter() - t_var0, 2), "device_gpu_s": 0.0, "mean_best_epoch": 0.0, "fold_histories": {}},
            )

    # Also run regularized to_scale LightGBM on the exact same 5 folds and insert into same table
    lgbm_metrics_rows: list[dict[str, Any]] = []
    if include_lightgbm:
        t_lgb0 = time.perf_counter()
        try:
            lgb_oof_phys, lgb_oof_scal, _ = _fit_lgbm_oof_arrays(ds, kfolds, max_train_rows=max_lgbm_rows, n_estimators=lgbm_estimators, seed=seed)
            oof_store["lightgbm_toscale_reg"] = (
                lgb_oof_phys,
                lgb_oof_scal,
                {"status": "OK (CPU)", "wall_s": round(time.perf_counter() - t_lgb0, 2), "device_gpu_s": 0.0, "mean_best_epoch": 0.0, "fold_histories": {}},
            )
        except Exception as exc:
            oof_store["lightgbm_toscale_reg"] = (
                np.empty((0,)),
                np.empty((0,)),
                {"status": f"FAILED: {str(exc)[:200]}", "wall_s": round(time.perf_counter() - t_lgb0, 2), "device_gpu_s": 0.0, "mean_best_epoch": 0.0, "fold_histories": {}},
            )

    summary_rows: list[dict[str, Any]] = []
    per_lead_rows: list[dict[str, Any]] = []

    ordered_names = [v["name"] for v in variant_list] + (["lightgbm_toscale_reg"] if include_lightgbm else [])
    for mname in ordered_names:
        pred_phys, pred_scal, meta = oof_store[mname]
        if meta["status"].startswith("FAILED") or baseline_phys is None:
            summary_rows.append({"model": mname, "status": meta["status"], "verdict": "REJECT" if mname != "baseline" else "FAILED"})
            continue

        row: dict[str, Any] = {
            "model": mname,
            "status": meta["status"],
            "wall_s": meta["wall_s"],
            "device_gpu_s": meta["device_gpu_s"],
            "mean_best_epoch": meta["mean_best_epoch"],
        }
        pass_gain = False
        no_hurt = True

        for g_idx, g_name in enumerate(GASES):
            m6_p = paired_tile_bootstrap_mean6(y_oof_phys[:, :, g_idx], pred_phys[:, :, g_idx], baseline_phys[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=seed + g_idx)
            m6_s = paired_tile_bootstrap_mean6(y_oof_scal[:, :, g_idx], pred_scal[:, :, g_idx], baseline_scal[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=100 + g_idx)

            pos_folds = 0
            for _, sl in fold_cell_slices:
                f_p_m = np.nanmean([r2_score(y_oof_phys[sl, k, g_idx], pred_phys[sl, k, g_idx]) for k in range(6)])
                f_p_b = np.nanmean([r2_score(y_oof_phys[sl, k, g_idx], baseline_phys[sl, k, g_idx]) for k in range(6)])
                if np.isfinite(f_p_m) and np.isfinite(f_p_b) and f_p_m > f_p_b:
                    pos_folds += 1

            row[f"{g_name}_mean6_R2_phys"] = round(m6_p["mean_r2"], 4)
            row[f"{g_name}_mean6_delta_phys"] = round(m6_p["delta_mean_r2"], 4)
            row[f"{g_name}_mean6_delta_lo_phys"] = round(m6_p["delta_lo"], 4)
            row[f"{g_name}_mean6_delta_hi_phys"] = round(m6_p["delta_hi"], 4)
            row[f"{g_name}_mean6_R2_toscale"] = round(m6_s["mean_r2"], 4)
            row[f"{g_name}_mean6_delta_toscale"] = round(m6_s["delta_mean_r2"], 4)
            row[f"{g_name}_pos_folds_phys"] = int(pos_folds)

            if mname not in ("baseline", "lightgbm_toscale_reg"):
                if g_name in ("NO2", "CO") and (m6_p["delta_lo"] > 0.0 or (m6_p["delta_mean_r2"] >= STEP2_KEEP_REJECT_RULE["min_gain_if_not_95ci"] and pos_folds >= STEP2_KEEP_REJECT_RULE["min_positive_folds"])):
                    pass_gain = True
                if m6_p["delta_mean_r2"] < STEP2_KEEP_REJECT_RULE["max_other_gas_regression"] or m6_p["delta_lo"] < -0.05:
                    no_hurt = False

            for h_idx, h_days in enumerate(HORIZONS_DAYS):
                r_p = r2_score(y_oof_phys[:, h_idx, g_idx], pred_phys[:, h_idx, g_idx])
                r_s = r2_score(y_oof_scal[:, h_idx, g_idx], pred_scal[:, h_idx, g_idx])
                bp = paired_tile_block_bootstrap(y_oof_phys[:, h_idx, g_idx], pred_phys[:, h_idx, g_idx], baseline_phys[:, h_idx, g_idx], tiles_oof, n_boot=n_boot, seed=seed)
                bs_ci = paired_tile_block_bootstrap(y_oof_scal[:, h_idx, g_idx], pred_scal[:, h_idx, g_idx], baseline_scal[:, h_idx, g_idx], tiles_oof, n_boot=n_boot, seed=seed)
                per_lead_rows.append(
                    {
                        "model": mname,
                        "gas": g_name,
                        "lead_days": int(h_days),
                        "R2_phys": round(r_p, 4),
                        "delta_vs_base_phys": round(bp["delta_r2"], 4),
                        "delta_lo_phys": round(bp["delta_r2_lo"], 4),
                        "delta_hi_phys": round(bp["delta_r2_hi"], 4),
                        "R2_toscale": round(r_s, 4),
                        "delta_vs_base_toscale": round(bs_ci["delta_r2"], 4),
                        "delta_lo_toscale": round(bs_ci["delta_r2_lo"], 4),
                        "delta_hi_toscale": round(bs_ci["delta_r2_hi"], 4),
                    }
                )

        if mname == "baseline":
            row["verdict"] = "BASELINE"
        elif mname == "lightgbm_toscale_reg":
            row["verdict"] = "REF_LGBM"
        else:
            row["verdict"] = "KEEP" if (pass_gain and no_hurt) else "REJECT"
        summary_rows.append(row)

    kept = [r for r in summary_rows if r.get("verdict") == "KEEP"]
    recommended = max(kept, key=lambda r: r.get("NO2_mean6_delta_phys", 0.0) + r.get("CO_mean6_delta_phys", 0.0))["model"] if kept else "baseline"
    fold_histories_all = {m: oof_store[m][2]["fold_histories"] for m in ordered_names if m in oof_store}
    return {
        "mode": "step2_worldnet_small_5fold_ablations",
        "checkpoints_seeded_from_input": int(n_seeded),
        "keep_reject_rule": STEP2_KEEP_REJECT_RULE,
        "estimated_gpu_hours": estimate_step2_gpu_hours(n_variants=len(variant_list), n_folds=len(kfolds["folds"]), n_gpus=max(1, n_gpus)),
        "actual_device_gpu_hours": round(total_device_s / 3600.0, 4),
        "summary_table": summary_rows,
        "per_lead_table": per_lead_rows,
        "fold_histories": fold_histories_all,
        "passed_settings": [r["model"] for r in kept],
        "recommended_setup": recommended,
    }


def _fit_lgbm_oof_arrays(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Train regularized `to_scale` LightGBM on the identical 5 folds and return OOF `(phys, scal)` arrays."""
    import lightgbm as lgb
    from worldnet.cv import _even_place_rows, _extract_lgbm_cell_matrix, worldnet_lgbm_feature_names

    feat_names = worldnet_lgbm_feature_names()
    oof_p, oof_s = [], []
    for f_info in kfolds["folds"]:
        f = int(f_info["fold"])
        tr_idx = np.asarray(f_info["train_idx"], dtype=np.int64)
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
        valid_tr = ds["C"][tr_idx] > 0
        valid_va = ds["C"][va_idx] > 0
        X_tr = np.moveaxis(_extract_lgbm_cell_matrix(ds, tr_idx), 1, -1)[valid_tr]
        X_va = np.moveaxis(_extract_lgbm_cell_matrix(ds, va_idx), 1, -1)[valid_va]
        Y_tr_scal = to_scale(np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr].astype(np.float64), lib=np)
        place_tr = np.broadcast_to(ds["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        pred_va_s = np.full((len(X_va), 6, 3), np.nan, dtype=np.float32)

        for g_idx in range(3):
            for h_idx in range(6):
                y_col = Y_tr_scal[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_col))[0]
                if len(ok) < 20:
                    continue
                pick = _even_place_rows(place_tr, ok, max_train_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                lo, hi = np.percentile(y_col[pick], (0.2, 99.8))
                min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                mdl = lgb.LGBMRegressor(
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
                mdl.fit(X_tr[pick], np.clip(y_col[pick], lo, hi))
                pred_va_s[:, h_idx, g_idx] = mdl.predict(X_va).astype(np.float32)

        oof_s.append(pred_va_s)
        oof_p.append(from_scale(np.clip(pred_va_s, -12.0, 12.0)).astype(np.float32))
    return np.concatenate(oof_p, axis=0), np.concatenate(oof_s, axis=0), feat_names
