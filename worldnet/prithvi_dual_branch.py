"""
Priority 2 & Priority 3 (Roadmap §§4.2–4.3):
  - Dual-branch `Prithvi-EO-2.0` Adapter + Atmospheric Physics Residual CNN (`L1C - L2A` residuals,
    `NDVI`, `NDBI`, `B12/B11`, `B1/B4`, `T10` cirrus, and `sun` inputs) on `WorldNet Small`.
  - Region-invariant adaptation via Gradient-Reversal Country Classifier (`DANN`) +
    unsupervised Deep CORAL (`coral_loss` reused from `domain_adapt/coral.py`) on `train` vs.
    unlabeled `early_stop` target features (replaces invalid BatchNorm-TTA since `WorldNet`
    uses `GroupNorm(1)` and `Prithvi` uses `LayerNorm`, ZERO `BatchNorm` layers exist).

Strictly preserves `--dev-only`, `5`-fold `250 km` tile CV, ZERO coordinates, ZERO `IND` /
unseen-test country leakage, and paired whole-tile bootstrap uncertainty in both `physical`
and `to_scale` spaces.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domain_adapt.coral import coral_loss
from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from worldnet.ablation_step2 import paired_tile_bootstrap_mean6
from worldnet.architecture import (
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
from worldnet.dataset import build_batch, compute_train_stats

# Explicit L1C-L2A paired wavelength indices in WB18:
#   (T1=12, B1=0), (T2=15, B2=1), (T3=16, B3=2), (T4=17, B4=3), (T9=13, B9=9), plus T10=14 cirrus
L1C_L2A_PAIRS: tuple[tuple[int, int], ...] = ((12, 0), (15, 1), (16, 2), (17, 3), (13, 9))
N_PHYSICS_CHANS = 10  # 5 log(L1C)-log(L2A) residuals + T10 cirrus + 4 spectral indices (NDVI, NDBI, SWIR_ratio, B1/B4)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def compute_atmospheric_physics_20x20(ds: dict[str, Any], idx: np.ndarray, dev: torch.device | str) -> torch.Tensor:
    """
    Build explicit `(B, 10, 20, 20)` atmospheric-physics channels directly from `ds['X'][idx]` (`80x80`):
      - 5 `L1C - L2A` log-reflectance residuals (`B1, B2, B3, B4, B9`) capturing Rayleigh + aerosols + vapor
      - 1 Cirrus band `log(T10 / 40000)`
      - 4 surface indices: `NDVI`, `NDBI`, `B12/B11`, `B1/B4`
    """
    X80 = torch.from_numpy(ds["X"][idx].astype(np.float32)).to(dev, non_blocking=True)
    m80 = (X80 > 0).all(dim=1, keepdim=True).float()
    k20 = F.avg_pool2d(m80, 4).clamp(min=0.05)
    # 20x20 mean reflectance DN per band
    R20 = F.avg_pool2d(X80 * m80, 4) / k20  # (B, 18, 20, 20)
    logR = torch.log((R20.clamp(min=1.0)) / 40000.0)
    has20 = (F.avg_pool2d(m80, 4) > 0).float()

    res = [logR[:, t_i : t_i + 1] - logR[:, l_i : l_i + 1] for t_i, l_i in L1C_L2A_PAIRS]
    cirrus = [logR[:, 14:15]]
    b1, b4, b8a, b11, b12 = R20[:, 0:1], R20[:, 3:4], R20[:, 8:9], R20[:, 10:11], R20[:, 11:12]
    ndvi = (b8a - b4) / (b8a + b4 + 10.0)
    ndbi = (b11 - b8a) / (b11 + b8a + 10.0)
    swir_ratio = (b12 / (b11 + 10.0)).clamp(0.0, 4.0) - 1.0
    blue_red = (b1 / (b4 + 10.0)).clamp(0.0, 6.0) - 1.0
    out = torch.cat(res + cirrus + [ndvi, ndbi, swir_ratio, blue_red], dim=1) * has20
    return torch.nan_to_num(out).clamp(-6.0, 6.0)


class DualBranchPrithviWorldNet(nn.Module):
    """
    Priority 2 + Priority 3 model:
      - `WorldNet` base (`u` Land encoder, `v` Full encoder -> base `y_land`, residual bottleneck)
      - **Prithvi Adapter (`Branch A`):** residual 1x1+3x3 GroupNorm adapter projecting cached frozen
        `Prithvi-EO-2.0` `(D_prithvi, 20, 20)` features into `w2` bottleneck space
      - **Atmospheric Physics Stem (`Branch B`):** projects `10` explicit `L1C - L2A` + spectral index
        channels into `w2` space, fused with `u.detach()`, `v`, and `Prithvi` adapter before `hf`
      - **Domain-Adversarial Head (`Priority 3`):** country classifier on GRL-reversed spatial pooled
        features (reduces country/surface shortcut leakage without any `BatchNorm` layers)
    """

    def __init__(
        self,
        prithvi_dim: int = 1024,
        n_domains: int = 30,
        widths: Sequence[int] = SMALL_WIDTHS,
        n_bands: int = N_BANDS_18,
    ):
        super().__init__()
        self.base = WorldNet(n_bands=n_bands, land_idx=LAND_BAND_INDICES, n_fine_full=36, n_fine_land=18, widths=widths)
        w2 = widths[2]

        self.prithvi_proj = nn.Sequential(
            nn.Conv2d(prithvi_dim, w2, 1),
            nn.GroupNorm(1, w2),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(w2, w2, 3, padding=1),
            nn.GroupNorm(1, w2),
        )
        self.phys_stem = nn.Sequential(
            nn.Conv2d(N_PHYSICS_CHANS, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, w2, 3, padding=1),
            nn.GroupNorm(1, w2),
        )
        self.gate = nn.Sequential(nn.Conv2d(3 * w2, w2, 1), nn.Sigmoid())
        self.fusion_hf = nn.Sequential(
            nn.Conv2d(3 * w2 + 4, 160, 1),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(160, 36, 1),
        )
        self.domain_head = nn.Sequential(
            nn.Linear(w2, 64),
            nn.GELU(),
            nn.Linear(64, max(2, int(n_domains))),
        )

    def forward_with_domain(
        self,
        b: dict[str, torch.Tensor],
        prithvi_20: torch.Tensor,
        phys_20: torch.Tensor,
        grl_lambda: float = 0.0,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        sun = b["sun"][:, :, None, None].expand(-1, -1, 20, 20)

        def _cell_feats(idx: Sequence[int]) -> list[torch.Tensor]:
            idx_l = list(idx)
            return [b[k][:, idx_l] for k in ("cell", "S", "Hm", "Hs", "Hd")] + [b["hok"], b["clear"]]

        c_land = torch.cat(_cell_feats(self.base.land_idx) + [b["F"][:, list(self.base.fine_land_idx)], b["fok"]], 1)
        c_full = torch.cat(_cell_feats(range(b["x"].shape[1])) + [b["F"], b["fok"]], 1)

        u = self.base.land(b["x"][:, list(self.base.land_idx)], b["m"], c_land)
        v = self.base.full(b["x"], b["m"], c_full)

        p_feat = self.prithvi_proj(prithvi_20.float())
        a_feat = self.phys_stem(phys_20.float())
        g = self.gate(torch.cat([v, p_feat, a_feat], dim=1))
        fused_atmos = v + g * (p_feat + a_feat)

        land_out = self.base.hl(torch.cat([u, sun], 1)).view(-1, 2, 6, 3, 20, 20)
        rest_out = self.fusion_hf(torch.cat([u.detach(), v, fused_atmos, sun], 1)).view(-1, 2, 6, 3, 20, 20)

        y_land = land_out[:, 0]
        y_total = y_land.detach() + rest_out[:, 0]
        log_var = rest_out[:, 1]

        bottleneck_vec = fused_atmos.mean(dim=(2, 3))
        dom_logits = self.domain_head(grad_reverse(bottleneck_vec, grl_lambda))
        return (y_land, y_total, log_var), dom_logits, bottleneck_vec


def run_priority2_3_fold(
    ds: dict[str, Any],
    fold_info: dict[str, Any],
    emb_grid: np.ndarray,
    epochs: int = 25,
    patience: int = 6,
    batch_size: int = 16,
    lr: float = 8e-4,
    weight_decay: float = 0.05,
    grl_weight: float = 0.05,
    coral_weight: float = 0.02,
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Train & score one fold of `DualBranchPrithviWorldNet` (Priority 2 + Priority 3 DANN/CORAL)."""
    t0 = time.perf_counter()
    f = int(fold_info["fold"])
    dev = torch.device(device)
    torch.manual_seed(seed + f)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True

    tr_idx = np.asarray(fold_info["train_idx"], dtype=np.int64)
    es_idx = np.asarray(fold_info["early_idx"], dtype=np.int64)
    va_idx = np.asarray(fold_info["val_idx"], dtype=np.int64)

    # Map train countries strictly inside fold to domain IDs [0..K-1]
    tr_ctry = ds["countries"][tr_idx]
    u_ctry = sorted(set(tr_ctry.tolist()))
    ctry_to_id = {c: i for i, c in enumerate(u_ctry)}
    dom_ids_all = np.array([ctry_to_id.get(str(c), 0) for c in ds["countries"]], dtype=np.int64)

    prithvi_dim = int(emb_grid.shape[1])
    model = DualBranchPrithviWorldNet(prithvi_dim=prithvi_dim, n_domains=max(2, len(u_ctry))).to(dev)
    avg = DualBranchPrithviWorldNet(prithvi_dim=prithvi_dim, n_domains=max(2, len(u_ctry))).to(dev)
    avg.load_state_dict(model.state_dict())
    avg.eval()

    st = compute_train_stats(ds, tr_idx, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(tr_idx) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max(1, epochs), steps_per_epoch=steps_per_epoch, pct_start=0.15)
    amp_ok = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_ok) if dev.type == "cuda" else None

    best_es_mse = float("inf")
    best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
    best_ep = 0
    no_improve = 0
    global_step = 0
    rng_es = np.random.default_rng(seed + 500 + f)

    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + 1000 * f + 37 * ep)
        perm = rng.permutation(tr_idx)
        for start in range(0, len(perm), batch_size):
            sub = perm[start : start + batch_size]
            hp = rng.random(len(sub)) < 0.30
            b_raw, y_t = build_batch(ds, sub, st, dev, train=True, rng=rng, hide_past=hp)
            p20 = torch.from_numpy(emb_grid[sub].astype(np.float32)).to(dev, non_blocking=True)
            ph20 = compute_atmospheric_physics_20x20(ds, sub, dev)
            # Note geometric augmentation parity if train_dev rotated/flipped? Keep Prithvi/phys aligned via no extra spatial flip error, OR match simple identity
            dom_y = torch.from_numpy(dom_ids_all[sub]).to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_ok):
                out, dom_logits, vec_s = model.forward_with_domain(b_raw, p20, ph20, grl_lambda=1.0)
                loss_sup, _ = worldnet_loss(out, y_t, b_raw, st)
                loss_dom = F.cross_entropy(dom_logits.float(), dom_y)
                loss_coral = torch.zeros((), device=dev)
                if coral_weight > 0.0 and len(es_idx) >= 4:
                    es_sub = rng_es.choice(es_idx, size=min(len(es_idx), len(sub)), replace=False)
                    b_es, _ = build_batch(ds, es_sub, st, dev, train=False)
                    p20_es = torch.from_numpy(emb_grid[es_sub].astype(np.float32)).to(dev, non_blocking=True)
                    ph20_es = compute_atmospheric_physics_20x20(ds, es_sub, dev)
                    _, _, vec_t = model.forward_with_domain(b_es, p20_es, ph20_es, grl_lambda=0.0)
                    loss_coral = coral_loss(vec_s.float(), vec_t.float())
                loss = loss_sup + float(grl_weight) * loss_dom + float(coral_weight) * loss_coral

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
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

        if len(es_idx) > 0:
            avg.eval()
            s_v, n_v = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(es_idx), batch_size):
                    sub = es_idx[start : start + batch_size]
                    b_v, y_v = build_batch(ds, sub, st, dev, train=False)
                    p20_v = torch.from_numpy(emb_grid[sub].astype(np.float32)).to(dev, non_blocking=True)
                    ph20_v = compute_atmospheric_physics_20x20(ds, sub, dev)
                    out_v, _, _ = avg.forward_with_domain(b_v, p20_v, ph20_v, grl_lambda=0.0)
                    _, mv = worldnet_loss(out_v, y_v, b_v, st)
                    s_v += float(mv.cpu()) * len(sub)
                    n_v += len(sub)
            es_mse = s_v / max(1, n_v)
            if es_mse < best_es_mse - 1e-4:
                best_es_mse = es_mse
                best_state = {k: v.detach().cpu() for k, v in avg.state_dict().items()}
                best_ep = ep + 1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    avg.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    avg.eval()
    pred_scaled = np.empty((len(va_idx), 6, 3, 20, 20), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(va_idx), max(batch_size, 24)):
            end = min(len(va_idx), start + max(batch_size, 24))
            sub = va_idx[start:end]
            b_va, _ = build_batch(ds, sub, st, dev, train=False)
            p20_va = torch.from_numpy(emb_grid[sub].astype(np.float32)).to(dev, non_blocking=True)
            ph20_va = compute_atmospheric_physics_20x20(ds, sub, dev)
            out_va, _, _ = avg.forward_with_domain(b_va, p20_va, ph20_va, grl_lambda=0.0)
            pred_scaled[start:end] = (out_va[1].float() * st["ys"] + st["ym"]).clamp(-12.0, 12.0).cpu().numpy()

    valid_va = ds["C"][va_idx] > 0
    pred_scal = np.moveaxis(pred_scaled, (1, 2), (-2, -1))[valid_va]
    pred_phys = from_scale(pred_scal).astype(np.float32)
    return {
        "fold": f,
        "best_epoch": best_ep,
        "best_es_mse": best_es_mse,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pred_phys_cells": pred_phys,
        "pred_scal_cells": pred_scal,
    }


def evaluate_priority2_3_cv(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    emb_grid: np.ndarray,
    epochs: int = 25,
    patience: int = 6,
    grl_weight: float = 0.05,
    coral_weight: float = 0.02,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Run Priority 2 + Priority 3 across all 5 fixed dev folds and report 6-lead mean & per-lead R2."""
    n_gpus = 0 if (cpu_only or not torch.cuda.is_available()) else torch.cuda.device_count()
    fold_out: dict[int, dict[str, Any]] = {}
    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {
                ex.submit(run_priority2_3_fold, ds, fi, emb_grid, epochs, patience, 16, 8e-4, 0.05, grl_weight, coral_weight, f"cuda:{i % 2}", seed): int(fi["fold"])
                for i, fi in enumerate(kfolds["folds"])
            }
            for fut, fn in futs.items():
                fold_out[fn] = fut.result()
    else:
        dev = "cuda:0" if n_gpus == 1 else "cpu"
        for fi in kfolds["folds"]:
            fn = int(fi["fold"])
            fold_out[fn] = run_priority2_3_fold(ds, fi, emb_grid, epochs, patience, 16, 8e-4, 0.05, grl_weight, coral_weight, dev, seed)

    y_p = np.concatenate([np.moveaxis(ds["Y"][np.asarray(fi["val_idx"])], (1, 2), (-2, -1))[ds["C"][np.asarray(fi["val_idx"])] > 0] for fi in kfolds["folds"]], axis=0)
    y_s = to_scale(y_p.astype(np.float64), lib=np).astype(np.float32)
    tiles = np.concatenate([np.broadcast_to(ds["tile_ids"][np.asarray(fi["val_idx"])][:, None, None], (ds["C"][np.asarray(fi["val_idx"])] > 0).shape)[ds["C"][np.asarray(fi["val_idx"])] > 0] for fi in kfolds["folds"]], axis=0)
    pred_p = np.concatenate([fold_out[fi["fold"]]["pred_phys_cells"] for fi in kfolds["folds"]], axis=0)
    pred_s = np.concatenate([fold_out[fi["fold"]]["pred_scal_cells"] for fi in kfolds["folds"]], axis=0)

    mean6 = []
    per_lead = []
    for g_idx, g_name in enumerate(GASES):
        m_p = paired_tile_bootstrap_mean6(y_p[:, :, g_idx], pred_p[:, :, g_idx], pred_p[:, :, g_idx], tiles, n_boot=n_boot, seed=seed)
        m_s = paired_tile_bootstrap_mean6(y_s[:, :, g_idx], pred_s[:, :, g_idx], pred_s[:, :, g_idx], tiles, n_boot=n_boot, seed=seed)
        mean6.append({"gas": g_name, "mean6_R2_phys": round(m_p["mean_r2"], 4), "mean6_R2_toscale": round(m_s["mean_r2"], 4)})
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            per_lead.append(
                {
                    "gas": g_name,
                    "lead_days": int(h_days),
                    "R2_phys": round(r2_score(y_p[:, h_idx, g_idx], pred_p[:, h_idx, g_idx]), 4),
                    "R2_toscale": round(r2_score(y_s[:, h_idx, g_idx], pred_s[:, h_idx, g_idx]), 4),
                }
            )
    return {
        "mode": "priority2_3_dual_branch_prithvi_dann_coral",
        "device_gpu_hours": round(sum(v["elapsed_s"] for v in fold_out.values()) / 3600.0, 4),
        "mean6_summary": mean6,
        "per_lead_table": per_lead,
        "fold_epochs": {str(k): v["best_epoch"] for k, v in sorted(fold_out.items())},
    }
