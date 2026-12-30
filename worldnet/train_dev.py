"""
Development-only (`--dev-only`) trainer and evaluator for Model 1 (`WorldNet Large` +
`WorldNet Small` + `LightGBM` blend) on 18-band Sentinel-2 `w_*.npz` tiles.

Strict scientific & split guarantees:
  - Excludes `IND` and `FIXED_UNSEEN_TEST_COUNTRIES` BEFORE normalization, LightGBM, or WorldNet fitting.
  - Evaluates strictly on `FIXED_VAL_COUNTRIES` (`ITA, MAR, BRA, JPN, CAN`, `< 2025-01-01`).
  - Uncertainty is computed strictly via `paired_tile_block_bootstrap` resampling whole `tile_ids`.
  - Reports validation shortcut probes (`land_only`, `no_past`, `other_date`, `blue_other_date`,
    `other_place`, `no_sun`) and optional `10 / 30 / 60`-date learning curve checks.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Sequence
import numpy as np
import torch

from phase0.baselines import LightGBMBandsBaseline, SeasonOnlyBaseline
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.learning_curve import PRE_REGISTERED_LEARNING_CURVE_GATES, run_baseline_learning_curve
from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    FIXED_VAL_COUNTRIES,
    assert_no_crutch_features,
    build_split_assignments,
)
from worldnet.architecture import (
    BLUE_BAND_INDICES,
    GASES,
    HORIZONS_DAYS,
    LAND_BAND_INDICES,
    LARGE_WIDTHS,
    N_BANDS_18,
    SMALL_WIDTHS,
    WorldNet,
    from_scale,
    worldnet_loss,
)
from worldnet.dataset import build_batch, compute_train_stats

PROBE_NAMES = ("total", "land_only", "no_past", "other_date", "blue_other_date", "other_place", "no_sun")

# Pre-stated development acceptance gates for WorldNet Model 1 on FIXED_VAL_COUNTRIES
DEV_WORLDNET_GATES: dict[str, Any] = {
    "uncertainty_unit": "tile_block_bootstrap",
    "lead0_min_r2": {"NO2": 0.15, "SO2": 0.00, "CO": 0.30},
    "require_beats_season_95ci": {"NO2": True, "SO2": False, "CO": True},
    "max_other_date_drop_expected": True,  # real spectral signal should degrade when date is scrambled
}


def build_dev_only_splits(ds: dict[str, Any], buffer_km: float = 250.0) -> dict[str, np.ndarray]:
    """
    Build leakage-free development train/val masks strictly excluding `IND` and
    `FIXED_UNSEEN_TEST_COUNTRIES`, keeping only `dev` (`< 2025-01-01`) images.
    """
    countries = np.asarray(ds["countries"], dtype=str)
    if np.any(np.char.upper(countries) == "IND"):
        raise RuntimeError("IND tiles detected in --dev-only dataset; refuse execution to keep IND locked.")

    splits = build_split_assignments(
        countries=countries,
        lat=ds["lat"],
        lon=ds["lon"],
        days=ds["days"],
        locked_countries=FIXED_LOCKED_TEST_COUNTRIES,
        fixed_val_countries=FIXED_VAL_COUNTRIES,
        fixed_unseen_test_countries=FIXED_UNSEEN_TEST_COUNTRIES,
        buffer_km=buffer_km,
    )
    # Double-check validation contains zero locked/unseen countries
    val_countries = {str(c).upper() for c in countries[splits["val"]].tolist()}
    forbidden = val_countries & (set(FIXED_LOCKED_TEST_COUNTRIES) | set(FIXED_UNSEEN_TEST_COUNTRIES))
    if forbidden:
        raise RuntimeError(f"Forbidden test countries leaked into dev validation split: {sorted(forbidden)}")
    return splits


def worldnet_lgbm_feature_names() -> list[str]:
    """Feature names matching `ds['lgbm_X']` (94) + non-blue `F_land` (18) = 112 bands/sun features."""
    names: list[str] = []
    for prefix in ("L20", "W5x5", "TileMean", "Hm", "DiffHm"):
        for b in range(N_BANDS_18):
            names.append(f"{prefix}_b{b:02d}")
    for s in ("sun_elev", "day_len", "day_len_trend", "noon_anom"):
        names.append(s)
    for stat in ("fine_grad", "fine_iqr"):
        for b in LAND_BAND_INDICES:
            names.append(f"{stat}_b{b:02d}")
    assert_no_crutch_features(names)
    return names


def _ema_update(avg: WorldNet, model: WorldNet, decay: float) -> None:
    with torch.no_grad():
        for p_avg, p_src in zip(avg.parameters(), model.parameters()):
            p_avg.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
        for b_avg, b_src in zip(avg.buffers(), model.buffers()):
            b_avg.data.copy_(b_src.data)


def train_worldnet_model(
    ds: dict[str, Any],
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    widths: Sequence[int],
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    seed: int = 0,
    device: str = "cpu",
    use_amp: bool = True,
) -> dict[str, Any]:
    """Train one `WorldNet` variant (`Large` or `Small`) with AdamW, OneCycleLR, AMP, and EMA."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True

    st = compute_train_stats(ds, tr_idx, dev)
    model = WorldNet(widths=widths).to(dev)
    avg = WorldNet(widths=widths).to(dev)
    avg.load_state_dict(model.state_dict())
    avg.eval()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(tr_idx) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        epochs=max(1, epochs),
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
    )
    amp_enabled = bool(dev.type == "cuda" and use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if dev.type == "cuda" else None

    history: list[dict[str, float]] = []
    global_step = 0
    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + 1009 * ep)
        perm = rng.permutation(tr_idx)
        ep_loss = 0.0
        ep_mse = 0.0
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            sub = perm[start : start + batch_size]
            hide_past = rng.random(len(sub)) < 0.30
            opt.zero_grad(set_to_none=True)

            # Split into micro-chunks on GPU OOM
            chunks = 1
            while True:
                try:
                    sub_chunks = np.array_split(sub, chunks)
                    hp_chunks = np.array_split(hide_past, chunks)
                    total_l = 0.0
                    total_m = 0.0
                    for sc, hpc in zip(sub_chunks, hp_chunks):
                        b, y_t = build_batch(ds, sc, st, dev, train=True, rng=rng, hide_past=hpc)
                        with torch.amp.autocast("cuda", enabled=amp_enabled):
                            out = model(b)
                            loss, mse_val = worldnet_loss(out, y_t, b, st)
                            loss_scaled = loss / float(chunks)
                        if scaler is not None:
                            scaler.scale(loss_scaled).backward()
                        else:
                            loss_scaled.backward()
                        total_l += float(loss.detach().cpu()) / float(chunks)
                        total_m += float(mse_val.cpu()) / float(chunks)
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
            global_step += 1
            ema_decay = min(0.995, float(global_step) / float(global_step + 10))
            _ema_update(avg, model, ema_decay)
            ep_loss += total_l
            ep_mse += total_m
            n_batches += 1

        val_mse = float("nan")
        if len(val_idx) > 0:
            avg.eval()
            val_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for start in range(0, len(val_idx), batch_size):
                    sub = val_idx[start : start + batch_size]
                    b_v, y_v = build_batch(ds, sub, st, dev, train=False)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        out_v = avg(b_v)
                        _, mv = worldnet_loss(out_v, y_v, b_v, st)
                    val_sum += float(mv.cpu()) * len(sub)
                    val_n += len(sub)
            val_mse = val_sum / max(1, val_n)

        history.append(
            {
                "epoch": ep + 1,
                "train_loss": ep_loss / max(1, n_batches),
                "train_mse": ep_mse / max(1, n_batches),
                "val_norm_mse": val_mse,
            }
        )

    cpu_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
    return {
        "widths": tuple(widths),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "state_dict": cpu_state,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(dev),
    }


def _unscale_to_physical(pred_norm: torch.Tensor, st: dict[str, torch.Tensor]) -> np.ndarray:
    scaled = (pred_norm.float() * st["ys"] + st["ym"]).clamp(-12.0, 12.0).detach().cpu().numpy()
    return from_scale(scaled)


def predict_worldnet_with_probes(
    ds: dict[str, Any],
    tr_idx: np.ndarray,
    eval_idx: np.ndarray,
    state_dict: dict[str, torch.Tensor],
    widths: Sequence[int],
    device: str = "cpu",
    batch_size: int = 24,
    seed: int = 0,
    run_probes: bool = True,
) -> dict[str, np.ndarray]:
    """
    Predict physical `[NO2 umol/m2, SO2 umol/m2, CO mmol/m2]` over `(len(eval_idx), 6, 3, 20, 20)`
    plus validation sanity probes (`land_only`, `no_past`, `other_date`, `blue_other_date`,
    `other_place`, `no_sun`).
    """
    dev = torch.device(device)
    st = compute_train_stats(ds, tr_idx, dev)
    model = WorldNet(widths=widths).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in state_dict.items()})
    model.eval()

    n_ev = len(eval_idx)
    rng = np.random.default_rng(seed + 777)
    perm_other = rng.permutation(eval_idx)
    # Force non-self permutation for other_place when >= 2 tiles exist
    places = ds["place"][eval_idx]
    perm_place = perm_other.copy()
    if len(np.unique(places)) > 1:
        for i in range(n_ev):
            if ds["place"][perm_place[i]] == places[i]:
                cand = np.where(ds["place"][eval_idx] != places[i])[0]
                if len(cand) > 0:
                    perm_place[i] = eval_idx[int(rng.choice(cand))]

    preds: dict[str, np.ndarray] = {"total": np.empty((n_ev, 6, 3, 20, 20), dtype=np.float32)}
    if run_probes:
        for name in PROBE_NAMES:
            if name != "total":
                preds[name] = np.empty((n_ev, 6, 3, 20, 20), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_ev, batch_size):
            end = min(n_ev, start + batch_size)
            sub = eval_idx[start:end]
            b, _ = build_batch(ds, sub, st, dev, train=False)
            y_land, y_total, _ = model(b)
            preds["total"][start:end] = _unscale_to_physical(y_total, st)

            if not run_probes:
                continue
            preds["land_only"][start:end] = _unscale_to_physical(y_land, st)

            b_nopast, _ = build_batch(ds, sub, st, dev, train=False, hide_past=np.ones(len(sub), dtype=bool))
            preds["no_past"][start:end] = _unscale_to_physical(model(b_nopast)[1], st)

            b_swap, _ = build_batch(ds, perm_other[start:end], st, dev, train=False)
            b_other_date = {
                k: (b_swap[k] if k in ("x", "m", "cell", "S", "clear", "wt") else b[k])
                for k in b
            }
            b_other_date["Hd"] = (b_other_date["cell"] - b_other_date["Hm"]).clamp(-8.0, 8.0) * b_other_date["hok"] * (b_other_date["clear"] > 0).float()
            preds["other_date"][start:end] = _unscale_to_physical(model(b_other_date)[1], st)

            b_blue = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in b.items()}
            blue_l = list(BLUE_BAND_INDICES)
            for key in ("x", "cell", "S", "Hm", "Hs"):
                b_blue[key][:, blue_l] = b_swap[key][:, blue_l]
            b_blue["Hd"] = (b_blue["cell"] - b_blue["Hm"]).clamp(-8.0, 8.0) * b_blue["hok"] * (b_blue["clear"] > 0).float()
            preds["blue_other_date"][start:end] = _unscale_to_physical(model(b_blue)[1], st)

            b_op = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in b_swap.items()}
            b_place_swap, _ = build_batch(ds, perm_place[start:end], st, dev, train=False)
            b_place_swap["sun"] = b["sun"]
            preds["other_place"][start:end] = _unscale_to_physical(model(b_place_swap)[1], st)
            del b_op

            b_nosun = dict(b)
            b_nosun["sun"] = torch.zeros_like(b["sun"])
            preds["no_sun"][start:end] = _unscale_to_physical(model(b_nosun)[1], st)

    return preds


def _extract_lgbm_cell_matrix(ds: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Gather `(len(idx), 112, 20, 20)` features (`lgbm_X` + causal non-blue `F_land`)."""
    f_land = ds["F"][ds["place"][idx], : 2 * len(LAND_BAND_INDICES)].copy()
    f_land[~ds["fine_ok"][idx]] = np.nan
    return np.concatenate([ds["lgbm_X"][idx], f_land], axis=1).astype(np.float32)


def train_lightgbm_dev_half(
    ds: dict[str, Any],
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Train per-(gas, lead) LightGBM cell models strictly on `tr_idx` and predict on `val_idx`."""
    feat_names = worldnet_lgbm_feature_names()
    X_tr_grid = _extract_lgbm_cell_matrix(ds, tr_idx)
    valid_tr = ds["C"][tr_idx] > 0
    X_tr_flat = np.moveaxis(X_tr_grid, 1, -1)[valid_tr]  # (N_cells_tr, 112)
    Y_tr_flat = np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]  # (N_cells_tr, 6, 3)

    X_va_grid = _extract_lgbm_cell_matrix(ds, val_idx)
    valid_va = ds["C"][val_idx] > 0
    X_va_flat = np.moveaxis(X_va_grid, 1, -1)[valid_va]

    rng = np.random.default_rng(seed + 19)
    n_avail = len(X_tr_flat)
    if n_avail > max_train_rows:
        pick = np.sort(rng.choice(n_avail, size=max_train_rows, replace=False))
        X_fit = X_tr_flat[pick]
        Y_fit = Y_tr_flat[pick]
    else:
        X_fit = X_tr_flat
        Y_fit = Y_tr_flat

    preds_va_flat = np.full((len(X_va_flat), 6, 3), np.nan, dtype=np.float32)
    for g_idx in range(3):
        for h_idx in range(6):
            y_col = Y_fit[:, h_idx, g_idx]
            ok = np.isfinite(y_col)
            if ok.sum() < 20:
                continue
            mdl = LightGBMBandsBaseline(
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=min(25, max(5, int(ok.sum() // 10))),
                random_state=seed + 31 * g_idx + h_idx,
            ).fit(X_fit[ok], y_col[ok], feat_names)
            preds_va_flat[:, h_idx, g_idx] = mdl.predict(X_va_flat).astype(np.float32)

    preds_va_grid = np.full((len(val_idx), 6, 3, 20, 20), np.nan, dtype=np.float32)
    # Scatter flat `(M, 6, 3)` back into valid `(N, 20, 20, 6, 3)` then move axes
    tmp = np.full((len(val_idx), 20, 20, 6, 3), np.nan, dtype=np.float32)
    tmp[valid_va] = preds_va_flat
    preds_va_grid = np.moveaxis(tmp, (-2, -1), (1, 2)).copy()
    return preds_va_grid, feat_names


def _per_place_summary(y_t: np.ndarray, y_p: np.ndarray, tile_ids: np.ndarray) -> dict[str, float]:
    """Compute tile-level mean R2 (R2 of place averages) and median single-place R2."""
    u_tiles, inv = np.unique(tile_ids, return_inverse=True)
    place_true_means, place_pred_means, single_r2s = [], [], []
    for ti in range(len(u_tiles)):
        m = (inv == ti) & np.isfinite(y_t) & np.isfinite(y_p)
        if m.sum() < 2:
            continue
        yt, yp = y_t[m], y_p[m]
        place_true_means.append(float(np.mean(yt)))
        place_pred_means.append(float(np.mean(yp)))
        if np.var(yt) > 1e-12 and m.sum() >= 6:
            single_r2s.append(r2_score(yt, yp))
    return {
        "r2_place_means": r2_score(place_true_means, place_pred_means) if len(place_true_means) >= 3 else float("nan"),
        "median_single_place_r2": float(np.median(single_r2s)) if single_r2s else float("nan"),
        "n_eval_places": int(len(u_tiles)),
    }


def evaluate_worldnet_dev_only(
    ds: dict[str, Any],
    epochs: int = 12,
    batch_size: int = 16,
    max_lgbm_rows: int = 300_000,
    lgbm_estimators: int = 250,
    n_boot: int = 500,
    seed: int = 42,
    cpu_only: bool = False,
    run_curve: bool = False,
) -> dict[str, Any]:
    """
    End-to-end strict `--dev-only` Model 1 pipeline:
      - Splits strictly on `FIXED_VAL_COUNTRIES` (`IND` and unseen test countries excluded)
      - Trains `WorldNet Large` & `WorldNet Small` (parallel across `cuda:0` and `cuda:1` when 2 GPUs exist)
      - Trains `LightGBM` on causal band/history/fine-land features
      - Computes `WorldNet Avg`, `Model 1 Mix = 0.5*WorldNet_Avg + 0.5*LightGBM`, probes, and bootstrap CIs
    """
    splits = build_dev_only_splits(ds)
    tr_idx = np.where(splits["train"])[0]
    val_idx = np.where(splits["val"])[0]
    if len(tr_idx) < 4 or len(val_idx) < 2:
        raise RuntimeError(f"Insufficient dev rows: train={len(tr_idx)}, val={len(val_idx)}.")

    n_gpus = 0 if (cpu_only or not torch.cuda.is_available()) else torch.cuda.device_count()
    dev_large = "cuda:0" if n_gpus >= 1 else "cpu"
    dev_small = "cuda:1" if n_gpus >= 2 else dev_large

    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_large = ex.submit(train_worldnet_model, ds, tr_idx, val_idx, LARGE_WIDTHS, epochs, batch_size, 1e-3, 0.05, seed, dev_large, True)
            f_small = ex.submit(train_worldnet_model, ds, tr_idx, val_idx, SMALL_WIDTHS, epochs, batch_size, 1e-3, 0.05, seed + 1, dev_small, True)
            res_large = f_large.result()
            res_small = f_small.result()
    else:
        res_large = train_worldnet_model(ds, tr_idx, val_idx, LARGE_WIDTHS, epochs, batch_size, 1e-3, 0.05, seed, dev_large, n_gpus >= 1)
        res_small = train_worldnet_model(ds, tr_idx, val_idx, SMALL_WIDTHS, epochs, batch_size, 1e-3, 0.05, seed + 1, dev_small, n_gpus >= 1)

    probes_large = predict_worldnet_with_probes(ds, tr_idx, val_idx, res_large["state_dict"], LARGE_WIDTHS, dev_large, max(batch_size, 16), seed, run_probes=True)
    probes_small = predict_worldnet_with_probes(ds, tr_idx, val_idx, res_small["state_dict"], SMALL_WIDTHS, dev_small, max(batch_size, 16), seed + 1, run_probes=False)
    lgbm_preds, feat_names = train_lightgbm_dev_half(ds, tr_idx, val_idx, max_train_rows=max_lgbm_rows, n_estimators=lgbm_estimators, seed=seed)

    # Flatten valid C20 > 0 cells on validation split with whole-tile IDs
    valid_va = ds["C"][val_idx] > 0
    tile_grid = np.broadcast_to(ds["tile_ids"][val_idx][:, None, None], valid_va.shape)
    days_grid = np.broadcast_to(ds["days"][val_idx][:, None, None], valid_va.shape)
    val_tile_cells = tile_grid[valid_va]
    val_days_cells = days_grid[valid_va]

    valid_tr = ds["C"][tr_idx] > 0
    days_tr_grid = np.broadcast_to(ds["days"][tr_idx][:, None, None], valid_tr.shape)
    tr_days_cells = days_tr_grid[valid_tr]

    def _flat(arr_5d: np.ndarray) -> np.ndarray:
        return np.moveaxis(arr_5d, (1, 2), (-2, -1))[valid_va]  # (N_cells, 6, 3)

    y_tr_cells = np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]
    y_va_cells = _flat(ds["Y"][val_idx])
    p_large = _flat(probes_large["total"])
    p_small = _flat(probes_small["total"])
    p_wnet = 0.5 * (p_large + p_small)
    p_lgbm = _flat(lgbm_preds)
    p_mix = np.where(np.isfinite(p_lgbm), 0.5 * (p_wnet + p_lgbm), p_wnet)

    y_true_map: dict[tuple[str, int], np.ndarray] = {}
    preds_map: dict[str, dict[tuple[str, int], np.ndarray]] = {
        "season_only": {},
        "lightgbm": {},
        "worldnet_large": {},
        "worldnet_small": {},
        "worldnet_avg": {},
        "model1_mix": {},
    }
    place_rows: list[dict[str, Any]] = []

    for g_idx, g_name in enumerate(GASES):
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            yt_tr = y_tr_cells[:, h_idx, g_idx]
            ok_tr = np.isfinite(yt_tr)
            sb = SeasonOnlyBaseline().fit(tr_days_cells[ok_tr], yt_tr[ok_tr])
            preds_map["season_only"][(g_name, h_days)] = sb.predict(val_days_cells)
            y_true_map[(g_name, h_days)] = y_va_cells[:, h_idx, g_idx]

            preds_map["lightgbm"][(g_name, h_days)] = p_lgbm[:, h_idx, g_idx]
            preds_map["worldnet_large"][(g_name, h_days)] = p_large[:, h_idx, g_idx]
            preds_map["worldnet_small"][(g_name, h_days)] = p_small[:, h_idx, g_idx]
            preds_map["worldnet_avg"][(g_name, h_days)] = p_wnet[:, h_idx, g_idx]
            preds_map["model1_mix"][(g_name, h_days)] = p_mix[:, h_idx, g_idx]

            if h_days == 0:
                for mname, arr in (
                    ("season_only", preds_map["season_only"][(g_name, 0)]),
                    ("lightgbm", p_lgbm[:, 0, g_idx]),
                    ("worldnet_avg", p_wnet[:, 0, g_idx]),
                    ("model1_mix", p_mix[:, 0, g_idx]),
                ):
                    ps = _per_place_summary(y_va_cells[:, 0, g_idx], arr, val_tile_cells)
                    ps.update({"gas": g_name, "lead_days": 0, "model": mname})
                    place_rows.append(ps)

    eval_df = evaluate_multi_horizon(
        y_true_map,
        preds_map,
        tile_ids=val_tile_cells,
        region="dev_val",
        ref_model="season_only",
        n_boot=n_boot,
        seed=seed,
    )

    # Probe breakdown for WorldNet Large at lead=0
    probe_summary: dict[str, dict[str, float]] = {}
    for pname in PROBE_NAMES:
        pf = _flat(probes_large[pname])
        probe_summary[pname] = {
            g_name: r2_score(y_va_cells[:, 0, g_idx], pf[:, 0, g_idx])
            for g_idx, g_name in enumerate(GASES)
        }

    # Check pre-stated lead-0 gates for Model 1 Mix
    gate_checks = []
    for row in eval_df.to_dict(orient="records"):
        if row["model"] == "model1_mix" and int(row["lead_days"]) == 0:
            g = row["gas"]
            req_r2 = float(DEV_WORLDNET_GATES["lead0_min_r2"][g])
            req_ci = bool(DEV_WORLDNET_GATES["require_beats_season_95ci"][g])
            passed = bool(np.isfinite(row["R2"]) and row["R2"] >= req_r2 and ((not req_ci) or row["beats_season_95ci"]))
            gate_checks.append(
                {
                    "gas": g,
                    "R2": row["R2"],
                    "R2_inside": row["R2_inside"],
                    "skill_vs_season": row["skill_vs_season"],
                    "skill_lo": row["skill_lo"],
                    "skill_hi": row["skill_hi"],
                    "beats_season_95ci": row["beats_season_95ci"],
                    "passed_gate": passed,
                }
            )

    # Optional 10/30/60 LightGBM learning curve check strictly on dev train/val
    curve_result = None
    if run_curve:
        tr_curve_x = np.moveaxis(_extract_lgbm_cell_matrix(ds, tr_idx), 1, -1)[valid_tr]
        va_curve_x = np.moveaxis(_extract_lgbm_cell_matrix(ds, val_idx), 1, -1)[valid_va]
        X_curve = np.concatenate([tr_curve_x, va_curve_x], axis=0)
        Y_curve = np.concatenate([y_tr_cells, y_va_cells], axis=0)
        # Re-order gases cleanly to phase0.baselines.GASES = ("NO2", "CO", "SO2")
        Y_curve_p0 = Y_curve[:, :, [0, 2, 1]]
        all_days_c = np.concatenate([tr_days_cells, val_days_cells], axis=0)
        tr_tier = np.broadcast_to(ds["curve_tier"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        va_tier = np.broadcast_to(ds["curve_tier"][val_idx][:, None, None], valid_va.shape)[valid_va]
        all_tier_c = np.concatenate([tr_tier, va_tier], axis=0)
        tr_tiles_c = np.broadcast_to(ds["tile_ids"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        all_tiles_c = np.concatenate([tr_tiles_c, val_tile_cells], axis=0)
        tr_ctry_c = np.broadcast_to(ds["countries"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        va_ctry_c = np.broadcast_to(ds["countries"][val_idx][:, None, None], valid_va.shape)[valid_va]
        all_ctry_c = np.concatenate([tr_ctry_c, va_ctry_c], axis=0)
        tr_lat_c = np.broadcast_to(ds["lat"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        va_lat_c = np.broadcast_to(ds["lat"][val_idx][:, None, None], valid_va.shape)[valid_va]
        tr_lon_c = np.broadcast_to(ds["lon"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        va_lon_c = np.broadcast_to(ds["lon"][val_idx][:, None, None], valid_va.shape)[valid_va]
        n_tr_c = len(tr_curve_x)
        n_tot_c = len(X_curve)
        tr_m_c = np.zeros(n_tot_c, dtype=bool)
        tr_m_c[:n_tr_c] = True
        curve_result = run_baseline_learning_curve(
            X=X_curve,
            Y=Y_curve_p0,
            days=all_days_c,
            curve_tier=all_tier_c,
            tile_ids=all_tiles_c,
            countries=all_ctry_c,
            lat=np.concatenate([tr_lat_c, va_lat_c], axis=0),
            lon=np.concatenate([tr_lon_c, va_lon_c], axis=0),
            train_mask=tr_m_c,
            eval_mask=~tr_m_c,
            feature_names=feat_names,
            eval_split_name="val",
            horizons_days=(0,),
            n_boot=min(n_boot, 250),
            seed=seed,
            gates=PRE_REGISTERED_LEARNING_CURVE_GATES,
        )

    # Report signed SO2 label statistics on val set (audit continuity)
    so2_val = y_va_cells[:, 0, 1]
    so2_ok = so2_val[np.isfinite(so2_val)]
    so2_stats = {
        "n_valid": int(len(so2_ok)),
        "mean_umol_m2": float(np.mean(so2_ok)) if len(so2_ok) else float("nan"),
        "median_umol_m2": float(np.median(so2_ok)) if len(so2_ok) else float("nan"),
        "negative_share": float(np.mean(so2_ok < 0.0)) if len(so2_ok) else float("nan"),
    }

    return {
        "mode": "dev_only_worldnet_model1",
        "s5p_input_used": False,
        "wri_training_labels_used": False,
        "modis_used": False,
        "ind_excluded": True,
        "unseen_countries_excluded": list(FIXED_UNSEEN_TEST_COUNTRIES),
        "val_countries_expected": list(FIXED_VAL_COUNTRIES),
        "val_countries_actual": sorted({str(c) for c in ds["countries"][val_idx].tolist()}),
        "n_train_scenes": int(len(tr_idx)),
        "n_val_scenes": int(len(val_idx)),
        "n_train_tiles": int(len(set(ds["tile_ids"][tr_idx].tolist()))),
        "n_val_tiles": int(len(set(ds["tile_ids"][val_idx].tolist()))),
        "n_val_cells": int(len(y_va_cells)),
        "n_gpus_used": int(n_gpus),
        "worldnet_large": {k: res_large[k] for k in ("widths", "n_params", "history", "elapsed_s", "device")},
        "worldnet_small": {k: res_small[k] for k in ("widths", "n_params", "history", "elapsed_s", "device")},
        "metrics_table": eval_df.to_dict(orient="records"),
        "place_level_lead0": place_rows,
        "probes_worldnet_large_lead0_r2": probe_summary,
        "gate_checks_lead0": gate_checks,
        "so2_val_label_stats": so2_stats,
        "learning_curve_10_30_60": curve_result,
    }
