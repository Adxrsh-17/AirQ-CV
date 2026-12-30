"""
Step 2 (GPU, run only after Step 1 approval): Controlled `WorldNet Small` ablations
across the fixed 5 folds by tile (`250 km` buffer, early stopping strictly on inner
training-fold tiles, never the scoring fold).

Variants:
  1. `baseline`:           widths=(32, 64, 128), lr=1e-3, batch=16, wd=0.05, 18 bands, land_loss=0.5, history=True
  2. `lr3e4_b64_wd01`:     widths=(32, 64, 128), lr=3e-4, batch=64, wd=0.10
  3. `narrow_24_48_96`:    widths=(24, 48, 96),  lr=1e-3, batch=16, wd=0.05
  4. `no_land_loss`:       land_loss_weight=0.0
  5. `no_history_inputs`:  always hide Hm/Hs/Hd (`hide_past=True` in train & eval)
  6. `shared_15_bands`:    Friend's 15 shared bands [B1..B12, T1, T9, T10] (drop T2, T3, T4)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any, Sequence
import numpy as np
import torch

from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from worldnet.architecture import GASES, HORIZONS_DAYS, LAND_BAND_INDICES, N_BANDS_18, SMALL_WIDTHS, WorldNet, from_scale, to_scale, worldnet_loss
from worldnet.dataset import build_batch, compute_train_stats

SHARED_15_BAND_INDICES: tuple[int, ...] = tuple(range(15))
SHARED_15_FINE_INDICES: tuple[int, ...] = tuple(range(18)) + tuple(18 + i for i in range(6)) + tuple(27 + i for i in range(6))

STEP2_KEEP_REJECT_RULE: dict[str, Any] = {
    "description": (
        "KEEP variant iff: (1) all 5 folds complete cleanly without failure, "
        "(2) either NO2 or CO improves across paired whole-tile evaluation vs baseline "
        "(paired 95% tile-CI lower bound > 0 OR gain >= +0.015 in >= 4/5 folds), AND "
        "(3) no clear regression on any gas (delta_R2 >= -0.02 and lower 95% tile-CI >= -0.05 at Lead 0)."
    ),
    "min_gain_if_not_95ci": 0.015,
    "min_positive_folds": 4,
    "max_other_gas_regression": -0.02,
}

STEP2_VARIANTS: list[dict[str, Any]] = [
    {"name": "baseline", "widths": SMALL_WIDTHS, "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
    {"name": "lr3e4_b64_wd01", "widths": SMALL_WIDTHS, "lr": 3e-4, "batch_size": 64, "weight_decay": 0.10, "land_loss_weight": 0.5, "use_history": True, "shared_15_only": False},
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


def _slice_batch_bands(b: dict[str, torch.Tensor], st: dict[str, torch.Tensor], shared_15_only: bool) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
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


def _run_one_fold_variant(
    ds: dict[str, Any],
    fold_info: dict[str, Any],
    variant: dict[str, Any],
    epochs: int,
    patience: int,
    checkpoint_dir: Path,
    device: str,
    seed: int,
) -> dict[str, Any]:
    f = int(fold_info["fold"])
    vname = str(variant["name"])
    ckpt_path = checkpoint_dir / f"{vname}_fold{f}.pt"
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if saved.get("completed"):
            return saved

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

    st_full = compute_train_stats(ds, tr_idx, dev)
    _, st_loss = _slice_batch_bands({"x": torch.empty(1, 18), "cell": torch.empty(1, 18), "S": torch.empty(1, 18), "Hm": torch.empty(1, 18), "Hs": torch.empty(1, 18), "Hd": torch.empty(1, 18), "F": torch.empty(1, 36)}, st_full, shared_15)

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

    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + 1000 * f + 37 * ep)
        perm = rng.permutation(tr_idx)
        for start in range(0, len(perm), bs):
            sub = perm[start : start + bs]
            hp = np.ones(len(sub), dtype=bool) if not use_hist else (rng.random(len(sub)) < 0.30)
            opt.zero_grad(set_to_none=True)
            chunks = 1
            while True:
                try:
                    for sc, hpc in zip(np.array_split(sub, chunks), np.array_split(hp, chunks)):
                        b_raw, y_t = build_batch(ds, sc, st_full, dev, train=True, rng=rng, hide_past=hpc)
                        b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)
                        with torch.amp.autocast("cuda", enabled=amp_enabled):
                            out = model(b_in)
                            loss, _ = worldnet_loss(out, y_t, b_in, st_loss, land_loss_weight=lw)
                            loss_s = loss / float(chunks)
                        if scaler is not None:
                            scaler.scale(loss_s).backward()
                        else:
                            loss_s.backward()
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
            decay = min(0.995, float(global_step) / float(global_step + 10))
            with torch.no_grad():
                for p_a, p_s in zip(avg.parameters(), model.parameters()):
                    p_a.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)
                for b_a, b_s in zip(avg.buffers(), model.buffers()):
                    b_a.data.copy_(b_s.data)

        # Evaluate early-stopping strictly on fold's inner early_stop tiles (NEVER val_idx)
        es_mse = float("nan")
        if len(es_idx) > 0:
            avg.eval()
            s_val, n_val = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(es_idx), bs):
                    sub = es_idx[start : start + bs]
                    hp = np.ones(len(sub), dtype=bool) if not use_hist else None
                    b_raw, y_v = build_batch(ds, sub, st_full, dev, train=False, hide_past=hp)
                    b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        out_v = avg(b_in)
                        _, mv = worldnet_loss(out_v, y_v, b_in, st_loss, land_loss_weight=lw)
                    s_val += float(mv.cpu()) * len(sub)
                    n_val += len(sub)
            es_mse = s_val / max(1, n_val)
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
            best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
            best_ep = ep + 1

    # Predict OOF on scoring fold `val_idx` using `best_state`
    avg.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    avg.eval()
    pred_scaled = np.empty((len(va_idx), 6, 3, 20, 20), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(va_idx), max(bs, 24)):
            end = min(len(va_idx), start + max(bs, 24))
            sub = va_idx[start:end]
            hp = np.ones(len(sub), dtype=bool) if not use_hist else None
            b_raw, _ = build_batch(ds, sub, st_full, dev, train=False, hide_past=hp)
            b_in, _ = _slice_batch_bands(b_raw, st_full, shared_15)
            out_va = avg(b_in)[1].float()
            pred_scaled[start:end] = (out_va * st_loss["ys"] + st_loss["ym"]).clamp(-12.0, 12.0).cpu().numpy()

    valid_va = ds["C"][va_idx] > 0
    pred_scal_cells = np.moveaxis(pred_scaled, (1, 2), (-2, -1))[valid_va]
    pred_phys_cells = from_scale(pred_scal_cells).astype(np.float32)
    result = {
        "completed": True,
        "variant": vname,
        "fold": f,
        "best_epoch": int(best_ep),
        "best_early_stop_norm_mse": float(best_es_mse),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pred_phys_cells": pred_phys_cells,
        "pred_scal_cells": pred_scal_cells,
        "state_dict": best_state,
    }
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(result, ckpt_path)
    return result


def run_step2_ablations(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    out_dir: str | Path,
    variants: Sequence[dict[str, Any]] = STEP2_VARIANTS,
    epochs: int = 30,
    patience: int = 6,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Run all Step 2 `WorldNet Small` ablations across 5 folds with paired-by-tile keep/reject verdicts."""
    ckpt_dir = Path(out_dir) / "checkpoints_step2"
    n_gpus = 0 if (cpu_only or not torch.cuda.is_available()) else torch.cuda.device_count()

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

    baseline_phys = None
    run_rows: list[dict[str, Any]] = []
    total_device_s = 0.0

    for var in variants:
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

            if vname == "baseline" or baseline_phys is None:
                baseline_phys = oof_phys

            row: dict[str, Any] = {
                "variant": vname,
                "status": "OK",
                "wall_s": round(time.perf_counter() - t_var0, 2),
                "device_gpu_s": round(fold_s, 2),
                "mean_best_epoch": round(mean_ep, 1),
            }
            pos_fold_gains = {g: 0 for g in GASES}
            pass_gain = False
            no_hurt = True

            for g_idx, g_name in enumerate(GASES):
                r2_phys = r2_score(y_oof_phys[:, 0, g_idx], oof_phys[:, 0, g_idx])
                r2_scal = r2_score(y_oof_scal[:, 0, g_idx], oof_scal[:, 0, g_idx])
                boot = paired_tile_block_bootstrap(y_oof_phys[:, 0, g_idx], oof_phys[:, 0, g_idx], baseline_phys[:, 0, g_idx], tiles_oof, n_boot=n_boot, seed=seed)
                for _, sl in fold_cell_slices:
                    r_v = r2_score(y_oof_phys[sl, 0, g_idx], oof_phys[sl, 0, g_idx])
                    r_b = r2_score(y_oof_phys[sl, 0, g_idx], baseline_phys[sl, 0, g_idx])
                    if np.isfinite(r_v) and np.isfinite(r_b) and r_v > r_b:
                        pos_fold_gains[g_name] += 1

                row[f"{g_name}_lead0_R2_phys"] = r2_phys
                row[f"{g_name}_lead0_R2_toscale"] = r2_scal
                row[f"{g_name}_delta_vs_base"] = boot["delta_r2"]
                row[f"{g_name}_delta_lo"] = boot["delta_r2_lo"]
                row[f"{g_name}_delta_hi"] = boot["delta_r2_hi"]

                if vname != "baseline":
                    if g_name in ("NO2", "CO") and (boot["delta_r2_lo"] > 0.0 or (boot["delta_r2"] >= STEP2_KEEP_REJECT_RULE["min_gain_if_not_95ci"] and pos_fold_gains[g_name] >= STEP2_KEEP_REJECT_RULE["min_positive_folds"])):
                        pass_gain = True
                    if boot["delta_r2"] < STEP2_KEEP_REJECT_RULE["max_other_gas_regression"] or boot["delta_r2_lo"] < -0.05:
                        no_hurt = False

            row["verdict"] = "BASELINE" if vname == "baseline" else ("KEEP" if (pass_gain and no_hurt) else "REJECT")
            run_rows.append(row)
        except Exception as exc:
            run_rows.append({"variant": vname, "status": f"FAILED: {str(exc)[:180]}", "verdict": "REJECT"})

    kept = [r for r in run_rows if r.get("verdict") == "KEEP"]
    recommended = max(kept, key=lambda r: r.get("NO2_delta_vs_base", 0.0) + r.get("CO_delta_vs_base", 0.0))["variant"] if kept else "baseline"
    return {
        "keep_reject_rule": STEP2_KEEP_REJECT_RULE,
        "estimated_gpu_hours": estimate_step2_gpu_hours(n_variants=len(variants), n_folds=len(kfolds["folds"]), n_gpus=max(1, n_gpus)),
        "actual_device_gpu_hours": round(total_device_s / 3600.0, 4),
        "runs": run_rows,
        "recommended_setup": recommended,
    }
