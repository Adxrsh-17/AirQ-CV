"""
Kshirsagar et al. (2026): Geographic Bias Analysis and Unsupervised Deep CORAL (Remote Sens. 18, 1529).

Implements:
  1. Differentiable CORAL loss (§3.4.2 Eqs. 8-11): L_CORAL = ||C_S - C_T||_F^2 / (4 d^2).
  2. Multi-layer CORAL domain adapter aligning source spectral encodings with unlabeled
     target validation region encodings (ZERO Sentinel-5P target labels, ZERO locked IND/TN tuning).
  3. Per-region geographic bias audit (§4.2) & negative-transfer guard (§4.3 Texas -19.6% caveat).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.eval_protocol import mse_skill, r2_score
from phase0.splits import assert_no_crutch_features
from shortcuts.groups import resolve_band_group_indices


def _sample_covariance(feats: torch.Tensor, ridge: float = 1e-5) -> torch.Tensor:
    """Eqs. 9-10: unbiased d x d feature covariance with optional diagonal stabilization."""
    n = feats.shape[0]
    if n < 2:
        d = feats.shape[1]
        return torch.eye(d, dtype=feats.dtype, device=feats.device) * ridge
    mean = feats.mean(dim=0, keepdim=True)
    centered = feats - mean
    cov = (centered.T @ centered) / float(n - 1)
    if ridge > 0.0:
        cov = cov + torch.eye(feats.shape[1], dtype=feats.dtype, device=feats.device) * ridge
    return cov


def coral_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    ridge: float = 1e-5,
) -> torch.Tensor:
    """Eq. 8: Deep CORAL Frobenius covariance distance scaled by 1 / (4 * d^2)."""
    d = max(1, source_features.shape[1])
    cs = _sample_covariance(source_features, ridge=ridge)
    ct = _sample_covariance(target_features, ridge=ridge)
    diff = cs - ct
    return torch.sum(diff * diff) / float(4 * d * d)


def multi_layer_coral_loss(
    source_layers: Sequence[torch.Tensor],
    target_layers: Sequence[torch.Tensor],
    layer_weights: Sequence[float] | None = None,
    ridge: float = 1e-5,
) -> torch.Tensor:
    """Eq. 11: weighted multi-layer CORAL alignment loss across encoder stages."""
    weights = list(layer_weights) if layer_weights is not None else [1.0] * len(source_layers)
    total = torch.zeros((), dtype=source_layers[0].dtype, device=source_layers[0].device)
    for w, fs, ft in zip(weights, source_layers, target_layers):
        total = total + float(w) * coral_loss(fs, ft, ridge=ridge)
    return total


class CORALSpectralNet(nn.Module):
    """Two-stage spectral encoder exposing multi-layer representations for Deep CORAL alignment."""

    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.05):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.enc2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.head = nn.Linear(hidden, 1)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h1 = self.enc1(x)
        h2 = self.enc2(h1)
        out = self.head(h2).squeeze(-1)
        return out, (h1, h2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_features(x)
        return out


@dataclass
class CORALConfig:
    hidden_dim: int = 64
    dropout: float = 0.05
    epochs: int = 80
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-2
    lambda_coral: float = 1.0  # tuned strictly on validation regions, never on locked test
    layer_weights: tuple[float, float] = (0.5, 1.0)
    use_amp: bool = True
    device_id: int | None = None
    use_cosine_lr: bool = False
    early_stopping: bool = False
    eval_interval: int = 5
    patience: int = 15
    already_log_scaled: bool = False
    seed: int = 0


class CORALDomainAdapter:
    """
    Fits `CORALSpectralNet` on labeled source regions plus UNLABELED target-validation imagery
    using multi-layer Deep CORAL (§3.4.2), guarding against negative transfer (§4.3).
    """

    def __init__(self, config: CORALConfig | None = None):
        self.config = config or CORALConfig()
        self.history_: list[dict[str, float]] = []

    def _preprocess(self, X: np.ndarray, fit_stats: bool = False) -> np.ndarray:
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0).copy()
        if self.spectral_cols_ and not self.config.already_log_scaled:
            Xf[:, self.spectral_cols_] = np.log(np.maximum(Xf[:, self.spectral_cols_], 1e-4))
        if fit_stats:
            self._mu = Xf.mean(axis=0, keepdims=True)
            self._sd = np.maximum(Xf.std(axis=0, keepdims=True), 1e-4)
        return ((Xf - self._mu) / self._sd).astype(np.float32)

    def fit(
        self,
        X_source: np.ndarray,
        y_source: np.ndarray,
        X_target_unlabeled: np.ndarray,
        feature_names: Sequence[str],
        source_weights: np.ndarray | None = None,
        X_val_sup: np.ndarray | None = None,
        y_val_sup: np.ndarray | None = None,
    ) -> "CORALDomainAdapter":
        assert_no_crutch_features(feature_names)
        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        self.feature_names_ = list(feature_names)
        groups = resolve_band_group_indices(feature_names)
        self.spectral_cols_ = groups["all_spectral"]

        ok = np.isfinite(y_source) & np.isfinite(X_source).all(axis=1)
        ok_t = np.isfinite(X_target_unlabeled).all(axis=1)
        if ok.sum() < 8 or ok_t.sum() < 4:
            raise ValueError("Insufficient finite rows for CORALDomainAdapter")

        Zs = self._preprocess(X_source[ok], fit_stats=True)
        Zt = self._preprocess(X_target_unlabeled[ok_t], fit_stats=False)
        ys = np.asarray(y_source[ok], dtype=np.float32)
        ws = (
            np.asarray(source_weights[ok], dtype=np.float32)
            if source_weights is not None
            else np.ones(len(ys), dtype=np.float32)
        )
        ws = ws / np.maximum(np.mean(ws), 1e-6)
        y_var = float(max(np.var(ys), 1e-4))

        if torch.cuda.is_available():
            dev_idx = 0 if cfg.device_id is None else int(cfg.device_id) % torch.cuda.device_count()
            dev = torch.device(f"cuda:{dev_idx}")
            torch.backends.cudnn.benchmark = True
        else:
            dev = torch.device("cpu")
        self._device = dev
        use_amp = bool(cfg.use_amp and dev.type == "cuda")
        self._model = CORALSpectralNet(Zs.shape[1], cfg.hidden_dim, cfg.dropout).to(dev)
        opt = torch.optim.AdamW(self._model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
            if cfg.use_cosine_lr
            else None
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if dev.type == "cuda":
            Xt_s = torch.from_numpy(Zs).pin_memory().to(dev, non_blocking=True)
            yt_s = torch.from_numpy(ys).pin_memory().to(dev, non_blocking=True)
            wt_s = torch.from_numpy(ws).pin_memory().to(dev, non_blocking=True)
            Xt_t = torch.from_numpy(Zt).pin_memory().to(dev, non_blocking=True)
        else:
            Xt_s = torch.from_numpy(Zs).to(dev)
            yt_s = torch.from_numpy(ys).to(dev)
            wt_s = torch.from_numpy(ws).to(dev)
            Xt_t = torch.from_numpy(Zt).to(dev)

        Xv_t = yv_t = None
        if cfg.early_stopping and X_val_sup is not None and y_val_sup is not None:
            ok_v = np.isfinite(y_val_sup) & np.isfinite(X_val_sup).all(axis=1)
            if ok_v.sum() >= 4:
                Xv_t = torch.from_numpy(self._preprocess(X_val_sup[ok_v], fit_stats=False)).to(dev)
                yv_t = torch.from_numpy(np.asarray(y_val_sup[ok_v], dtype=np.float32)).to(dev)

        n_s, n_t = len(Zs), len(Zt)
        bs = min(cfg.batch_size, n_s)
        self.history_ = []
        best_val = float("inf")
        best_state = None
        stale_epochs = 0

        for ep in range(cfg.epochs):
            self._model.train()
            perm = rng.permutation(n_s)
            sup_hist, cor_hist = [], []
            stepped = False
            for start in range(0, n_s, bs):
                idx_s = perm[start : start + bs]
                idx_t = rng.integers(0, n_t, size=max(min(bs, n_t), 4))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_s, feats_s = self._model.forward_features(Xt_s[idx_s])
                    _, feats_t = self._model.forward_features(Xt_t[idx_t])

                # Keep CORAL covariance & reductions strictly in fp32
                sup = (((pred_s.float() - yt_s[idx_s]) ** 2) * wt_s[idx_s]).mean() / y_var
                cor = multi_layer_coral_loss(
                    [f.float() for f in feats_s],
                    [f.float() for f in feats_t],
                    layer_weights=cfg.layer_weights,
                )
                loss = sup + float(cfg.lambda_coral) * cor

                opt.zero_grad(set_to_none=True)
                prev_scale = scaler.get_scale() if use_amp else None
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                if (not use_amp) or scaler.get_scale() >= prev_scale:
                    stepped = True
                sup_hist.append(float(sup.detach()))
                cor_hist.append(float(cor.detach()))

            if sched is not None and stepped:
                sched.step()

            self.history_.append(
                {
                    "epoch": float(ep),
                    "sup_loss": float(np.mean(sup_hist)),
                    "coral_loss": float(np.mean(cor_hist)),
                }
            )

            if cfg.early_stopping and Xv_t is not None and ((ep + 1) % max(cfg.eval_interval, 1) == 0 or ep == cfg.epochs - 1):
                self._model.eval()
                with torch.no_grad():
                    v_loss = float(F.mse_loss(self._model(Xv_t).float(), yv_t).item())
                if v_loss < best_val - 1e-6:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += cfg.eval_interval
                    if stale_epochs >= cfg.patience:
                        break

        if best_state is not None:
            self._model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self._preprocess(X, fit_stats=False)
        self._model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(Z), 1024):
                xb = torch.from_numpy(Z[s : s + 1024]).to(self._device)
                preds.append(self._model(xb).cpu().numpy())
        return np.concatenate(preds).astype(np.float32)


def per_region_bias_audit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regions: Sequence[str],
    y_season: np.ndarray | None = None,
    min_region_rows: int = 20,
    min_var_ratio: float = 0.05,
    ref_target_var: float | None = None,
) -> pd.DataFrame:
    """
    Kshirsagar et al. §4.2 geographic bias breakdown across regions/climates.
    Uses a unit-independent variance threshold: `var(y_region) >= min_var_ratio * ref_target_var`
    (where `ref_target_var` defaults to pooled finite target variance if omitted).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    regs = np.asarray(regions, dtype=str)
    all_ok = np.isfinite(yt) & np.isfinite(yp)
    ref_var = (
        float(ref_target_var)
        if ref_target_var is not None
        else (float(np.var(yt[all_ok], ddof=1)) if int(all_ok.sum()) >= 2 else 0.0)
    )
    rows = []
    for reg in sorted(np.unique(regs)):
        mk = regs == reg
        ok = mk & all_ok
        n = int(ok.sum())
        if n == 0:
            continue
        t_var = float(np.var(yt[ok], ddof=1)) if n >= 2 else 0.0
        var_ratio = float(t_var / ref_var) if ref_var > 1e-30 else 0.0
        degenerate = t_var <= 1e-12 * max(ref_var, 1e-30)
        r2_val = r2_score(yt[ok], yp[ok]) if (n >= 2 and not degenerate) else float("nan")
        inconclusive = bool((n < int(min_region_rows)) or degenerate or (var_ratio < float(min_var_ratio)))
        rows.append(
            {
                "region": str(reg),
                "n": n,
                "target_var": t_var,
                "ref_target_var": ref_var,
                "var_ratio": var_ratio,
                "R2": r2_val,
                "RMSE": float(np.sqrt(np.mean((yt[ok] - yp[ok]) ** 2))),
                "mean_bias": float(np.mean(yp[ok] - yt[ok])),
                "skill_vs_season": mse_skill(yt[ok], yp[ok], y_season[ok]) if y_season is not None else float("nan"),
                "inconclusive": inconclusive,
            }
        )
    return pd.DataFrame(rows)


def negative_transfer_guard(
    audit_before: pd.DataFrame,
    audit_after: pd.DataFrame,
    max_allowed_region_drop: float = 0.03,
    min_region_rows: int = 20,
    min_var_ratio: float = 0.05,
) -> dict:
    """
    Guard against Kshirsagar et al. §4.3 negative transfer and unit-independent small-variance
    distortion. Accepts CORAL only when every region satisfies `n >= min_region_rows` and
    `var_ratio >= min_var_ratio`, mean R2 improves, and worst-region R2 drop is within tolerance.
    """
    thresholds = {
        "min_region_rows": int(min_region_rows),
        "min_var_ratio": float(min_var_ratio),
        "max_allowed_region_drop": float(max_allowed_region_drop),
    }
    merged = audit_before.merge(audit_after, on="region", suffixes=("_before", "_after"))
    if merged.empty:
        return {
            "mean_delta_r2": 0.0,
            "worst_region_delta_r2": 0.0,
            "inconclusive": True,
            "inconclusive_regions": [],
            "adopt_coral": False,
            "thresholds": thresholds,
            "per_region": [],
        }

    per_region = []
    inc_regions = []
    for row in merged.itertuples():
        n_reg = int(getattr(row, "n_before"))
        t_var = float(getattr(row, "target_var_before", 0.0))
        ref_var = float(getattr(row, "ref_target_var_before", 0.0))
        var_ratio = float(getattr(row, "var_ratio_before", 0.0))
        row_inc = bool(getattr(row, "inconclusive_before", False))
        r2_b = float(row.R2_before)
        r2_a = float(row.R2_after)
        dr2 = float(r2_a - r2_b) if (np.isfinite(r2_b) and np.isfinite(r2_a)) else float("nan")
        inc = bool(row_inc or (n_reg < int(min_region_rows)) or (var_ratio < float(min_var_ratio)) or (not np.isfinite(dr2)))
        if inc:
            inc_regions.append(str(row.region))
        per_region.append(
            {
                "region": str(row.region),
                "n": n_reg,
                "target_var": t_var,
                "ref_target_var": ref_var,
                "var_ratio": var_ratio,
                "r2_before": r2_b,
                "r2_after": r2_a,
                "delta_r2": dr2,
                "inconclusive": inc,
            }
        )

    deltas = np.asarray([r["delta_r2"] for r in per_region], dtype=np.float64)
    any_inconclusive = bool(len(inc_regions) > 0 or not np.all(np.isfinite(deltas)))
    finite_d = deltas[np.isfinite(deltas)]
    mean_d = float(np.mean(finite_d)) if len(finite_d) else float("nan")
    worst_d = float(np.min(finite_d)) if len(finite_d) else float("nan")
    adopt = bool(
        (not any_inconclusive)
        and np.isfinite(mean_d)
        and np.isfinite(worst_d)
        and mean_d > 0.0
        and worst_d >= -abs(float(max_allowed_region_drop))
    )
    return {
        "mean_delta_r2": mean_d,
        "worst_region_delta_r2": worst_d,
        "inconclusive": any_inconclusive,
        "inconclusive_regions": inc_regions,
        "adopt_coral": adopt,
        "thresholds": thresholds,
        "per_region": per_region,
    }
