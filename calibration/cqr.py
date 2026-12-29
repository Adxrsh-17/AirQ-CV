"""
Romano et al. (NeurIPS 2019): Conformalized Quantile Regression (CQR).

Implements:
  1. Pinball check loss (§2) & shared-trunk multi-horizon quantile regressor (5 quantiles:
     [0.025, 0.10, 0.50, 0.90, 0.975] covering nominal 80% and 95% intervals cleanly).
  2. Split CQR (Algorithm 1, Eqs. 6-8) using disjoint TILE-GROUPED calibration split I2
     to respect spatial exchangeability caveats under geographic shift (Theorem 1).
  3. Asymmetric two-tailed calibration option (Theorem 2) and empirical coverage gates
     (80 +/- 2% and 95 +/- 1%) with 95% tile-block bootstrap CIs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.baselines import HORIZONS_DAYS
from phase0.splits import assert_no_crutch_features
from shortcuts.groups import resolve_band_group_indices


DEFAULT_QUANTILES = (0.025, 0.10, 0.50, 0.90, 0.975)


@dataclass
class CQRInterval:
    q_lo: np.ndarray
    q_hi: np.ndarray
    correction_lo: float
    correction_hi: float
    nominal_coverage: float


def pinball_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    quantiles: Sequence[float],
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Romano et al. §2 multi-quantile check function rho_alpha(y, y_hat)."""
    # y_true: (B, H), y_pred: (B, H, Q)
    q = torch.tensor(quantiles, dtype=y_pred.dtype, device=y_pred.device).view(1, 1, -1)
    err = y_true.unsqueeze(-1) - y_pred
    loss = torch.maximum(q * err, (q - 1.0) * err)
    if mask is not None:
        m = mask.unsqueeze(-1).float()
        return (loss * m).sum() / m.sum().clamp(min=1.0)
    return loss.mean()


class MultiHorizonQuantileNet(nn.Module):
    """Shared trunk outputting monotone non-crossing quantiles across forecast horizons."""

    def __init__(
        self,
        in_dim: int,
        n_horizons: int = len(HORIZONS_DAYS),
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        hidden: int = 64,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.n_horizons = n_horizons
        self.quantiles = tuple(quantiles)
        self.n_q = len(self.quantiles)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden, n_horizons * self.n_q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.trunk(x)).view(-1, self.n_horizons, self.n_q)
        # Parameterize quantile increments via softplus around the center anchor so quantiles never cross
        mid = self.n_q // 2
        anchor = raw[..., mid : mid + 1]
        if self.n_q == 1:
            return anchor
        lower_deltas = F.softplus(raw[..., :mid])
        upper_deltas = F.softplus(raw[..., mid + 1 :])
        # Cumulative backwards from anchor for lower quantiles, forwards for upper quantiles
        lowers = []
        cur = anchor
        for j in range(mid - 1, -1, -1):
            cur = cur - lower_deltas[..., j : j + 1]
            lowers.append(cur)
        lowers.reverse()
        uppers = []
        cur = anchor
        for j in range(upper_deltas.shape[-1]):
            cur = cur + upper_deltas[..., j : j + 1]
            uppers.append(cur)
        return torch.cat(lowers + [anchor] + uppers, dim=-1)


@dataclass
class QuantileTrainerConfig:
    hidden_dim: int = 64
    dropout: float = 0.05
    epochs: int = 80
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-2
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    horizons: tuple[int, ...] = HORIZONS_DAYS
    use_amp: bool = True
    use_cosine_lr: bool = True
    early_stopping: bool = True
    eval_interval: int = 5
    patience: int = 15
    device_id: int | None = None
    seed: int = 0


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample empirical quantile (1 - alpha) * (1 + 1/n) from Eq. 8."""
    s = np.sort(np.asarray(scores, dtype=np.float64)[np.isfinite(scores)])
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, (1.0 - float(alpha)) * (1.0 + 1.0 / float(n)))
    idx = min(n - 1, max(0, int(np.ceil(level * n)) - 1))
    return float(s[idx])


class SplitCQRCalibrator:
    """
    Fits `MultiHorizonQuantileNet` on proper training tiles I1 and conformalizes each horizon
    on held-out tile-grouped calibration set I2 via Split CQR (Algorithm 1, Eqs. 6-8) or Theorem 2.
    """

    def __init__(self, config: QuantileTrainerConfig | None = None):
        self.config = config or QuantileTrainerConfig()
        self.q_corr_symmetric_: dict[tuple[int, float], float] = {}
        self.q_corr_asym_: dict[tuple[int, float], tuple[float, float]] = {}

    def _preprocess(self, X: np.ndarray, fit_stats: bool = False) -> np.ndarray:
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0).copy()
        if self.spectral_cols_:
            Xf[:, self.spectral_cols_] = np.log(np.maximum(Xf[:, self.spectral_cols_], 1e-4))
        if fit_stats:
            self._mu = Xf.mean(axis=0, keepdims=True)
            self._sd = np.maximum(Xf.std(axis=0, keepdims=True), 1e-4)
        return ((Xf - self._mu) / self._sd).astype(np.float32)

    def fit(
        self,
        X_dev: np.ndarray,
        Y_dev: np.ndarray,
        feature_names: Sequence[str],
        tile_ids_dev: Sequence,
        cal_frac: float = 0.25,
    ) -> "SplitCQRCalibrator":
        """Train quantile regressor on proper train tiles (I1) and calibrate on disjoint tiles (I2)."""
        assert_no_crutch_features(feature_names)
        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        self.feature_names_ = list(feature_names)
        self.spectral_cols_ = resolve_band_group_indices(feature_names)["all_spectral"]

        Y_arr = np.asarray(Y_dev, dtype=np.float32)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        n_horizons = Y_arr.shape[1]
        self.n_horizons_ = n_horizons

        # Disjoint tile-grouped I1 / I2 split (never leak same-tile frames between fit and calibration)
        t_arr = np.asarray(tile_ids_dev)
        uniq_tiles = np.unique(t_arr)
        if len(uniq_tiles) >= 2:
            rng.shuffle(uniq_tiles)
            n_cal_tiles = max(1, int(np.round(cal_frac * len(uniq_tiles))))
            cal_tiles = set(uniq_tiles[:n_cal_tiles].tolist())
            is_cal = np.asarray([t in cal_tiles for t in t_arr], dtype=bool)
        else:
            perm_idx = rng.permutation(len(t_arr))
            n_cal = max(4, int(cal_frac * len(t_arr)))
            is_cal = np.zeros(len(t_arr), dtype=bool)
            is_cal[perm_idx[:n_cal]] = True

        tr_mask = ~is_cal
        Z_tr = self._preprocess(X_dev[tr_mask], fit_stats=True)
        Z_cal = self._preprocess(X_dev[is_cal], fit_stats=False)
        Y_tr = Y_arr[tr_mask]
        Y_cal = Y_arr[is_cal]

        if torch.cuda.is_available():
            dev_idx = 0 if cfg.device_id is None else int(cfg.device_id) % torch.cuda.device_count()
            dev = torch.device(f"cuda:{dev_idx}")
            torch.backends.cudnn.benchmark = True
        else:
            dev = torch.device("cpu")
        self._device = dev
        use_amp = bool(cfg.use_amp and dev.type == "cuda")
        self._model = MultiHorizonQuantileNet(
            Z_tr.shape[1], n_horizons=n_horizons, quantiles=cfg.quantiles, hidden=cfg.hidden_dim, dropout=cfg.dropout
        ).to(dev)
        opt = torch.optim.AdamW(self._model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
            if cfg.use_cosine_lr
            else None
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Hold out a small internal val slice from I1 ONLY so I2 stays untouched for conformal calibration
        n_s = len(Z_tr)
        if cfg.early_stopping and n_s >= 64:
            p_i1 = rng.permutation(n_s)
            n_val_i1 = max(8, int(0.15 * n_s))
            val_i1 = p_i1[:n_val_i1]
            tr_i1 = p_i1[n_val_i1:]
        else:
            val_i1 = None
            tr_i1 = np.arange(n_s)

        if dev.type == "cuda":
            Xt = torch.from_numpy(Z_tr[tr_i1]).pin_memory().to(dev, non_blocking=True)
            Yt = torch.from_numpy(np.nan_to_num(Y_tr[tr_i1], nan=0.0)).pin_memory().to(dev, non_blocking=True)
            Mt = torch.from_numpy(np.isfinite(Y_tr[tr_i1])).pin_memory().to(dev, non_blocking=True)
        else:
            Xt = torch.from_numpy(Z_tr[tr_i1]).to(dev)
            Yt = torch.from_numpy(np.nan_to_num(Y_tr[tr_i1], nan=0.0)).to(dev)
            Mt = torch.from_numpy(np.isfinite(Y_tr[tr_i1])).to(dev)

        Xv_i1 = Yv_i1 = Mv_i1 = None
        if val_i1 is not None:
            Xv_i1 = torch.from_numpy(Z_tr[val_i1]).to(dev)
            Yv_i1 = torch.from_numpy(np.nan_to_num(Y_tr[val_i1], nan=0.0)).to(dev)
            Mv_i1 = torch.from_numpy(np.isfinite(Y_tr[val_i1])).to(dev)

        n_fit = len(tr_i1)
        bs = min(cfg.batch_size, n_fit)
        best_val = float("inf")
        best_state = None
        stale_epochs = 0

        for ep in range(cfg.epochs):
            self._model.train()
            perm = rng.permutation(n_fit)
            stepped = False
            for s in range(0, n_fit, bs):
                idx = perm[s : s + bs]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    q_pred = self._model(Xt[idx])
                loss = pinball_loss(Yt[idx], q_pred.float(), cfg.quantiles, mask=Mt[idx])
                opt.zero_grad(set_to_none=True)
                prev_scale = scaler.get_scale() if use_amp else None
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                if (not use_amp) or scaler.get_scale() >= prev_scale:
                    stepped = True

            if sched is not None and stepped:
                sched.step()

            if Xv_i1 is not None and ((ep + 1) % max(cfg.eval_interval, 1) == 0 or ep == cfg.epochs - 1):
                self._model.eval()
                with torch.no_grad():
                    vq = self._model(Xv_i1).float()
                    v_loss = float(pinball_loss(Yv_i1, vq, cfg.quantiles, mask=Mv_i1).item())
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

        # Calibrate conformity scores E_i = max(q_lo - Y_i, Y_i - q_hi) on held-out I2 (Eq. 6)
        cal_q = self.predict_raw_quantiles(X_dev[is_cal])
        self.q_corr_symmetric_ = {}
        self.q_corr_asym_ = {}
        q_list = list(cfg.quantiles)
        for h in range(n_horizons):
            ok_h = np.isfinite(Y_cal[:, h])
            y_h = Y_cal[ok_h, h]
            for nominal in (0.80, 0.95):
                alpha = round(1.0 - nominal, 4)
                lo_q = round(alpha / 2.0, 4)
                hi_q = round(1.0 - alpha / 2.0, 4)
                if lo_q not in q_list or hi_q not in q_list:
                    continue
                li, hi = q_list.index(lo_q), q_list.index(hi_q)
                q_lo_cal = cal_q[ok_h, h, li]
                q_hi_cal = cal_q[ok_h, h, hi]
                e_sym = np.maximum(q_lo_cal - y_h, y_h - q_hi_cal)
                self.q_corr_symmetric_[(h, nominal)] = _conformal_quantile(e_sym, alpha=alpha)
                c_lo = _conformal_quantile(q_lo_cal - y_h, alpha=alpha / 2.0)
                c_hi = _conformal_quantile(y_h - q_hi_cal, alpha=alpha / 2.0)
                self.q_corr_asym_[(h, nominal)] = (c_lo, c_hi)
        return self

    def predict_raw_quantiles(self, X: np.ndarray) -> np.ndarray:
        Z = self._preprocess(X, fit_stats=False)
        self._model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(Z), 1024):
                xb = torch.from_numpy(Z[s : s + 1024]).to(self._device)
                out.append(self._model(xb).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def predict_interval(
        self,
        X: np.ndarray,
        horizon_idx: int = 0,
        nominal_coverage: float = 0.80,
        asymmetric: bool = False,
    ) -> CQRInterval:
        raw = self.predict_raw_quantiles(X)
        alpha = round(1.0 - nominal_coverage, 4)
        lo_q = round(alpha / 2.0, 4)
        hi_q = round(1.0 - alpha / 2.0, 4)
        q_list = list(self.config.quantiles)
        li, hi = q_list.index(lo_q), q_list.index(hi_q)

        q_lo = raw[:, horizon_idx, li]
        q_hi = raw[:, horizon_idx, hi]
        if asymmetric:
            c_lo, c_hi = self.q_corr_asym_[(horizon_idx, round(nominal_coverage, 2))]
        else:
            q_val = self.q_corr_symmetric_[(horizon_idx, round(nominal_coverage, 2))]
            c_lo, c_hi = q_val, q_val

        return CQRInterval(
            q_lo=(q_lo - c_lo).astype(np.float32),
            q_hi=(q_hi + c_hi).astype(np.float32),
            correction_lo=float(c_lo),
            correction_hi=float(c_hi),
            nominal_coverage=float(nominal_coverage),
        )


def evaluate_coverage_with_bootstrap(
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    tile_ids: Sequence,
    nominal: float = 0.80,
    tol: float = 0.02,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, float | bool]:
    """
    Evaluate empirical coverage, interval width, and 95% tile-block bootstrap CI.
    AirQ Phase 3 gate targets: 80 +/- 2% (tol=0.02) and 95 +/- 1% (tol=0.01).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(q_lo, dtype=np.float64)
    hi = np.asarray(q_hi, dtype=np.float64)
    t_arr = np.asarray(tile_ids)
    ok = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    yt, lo, hi, t_arr = yt[ok], lo[ok], hi[ok], t_arr[ok]

    covered = ((yt >= lo) & (yt <= hi)).astype(np.float64)
    width = np.maximum(0.0, hi - lo)
    emp_cov = float(np.mean(covered)) if len(covered) else float("nan")
    mean_w = float(np.mean(width)) if len(width) else float("nan")

    u_tiles, inv = np.unique(t_arr, return_inverse=True)
    n_tiles = len(u_tiles)
    if n_tiles < 2:
        cov_lo = cov_hi = emp_cov
    else:
        rng = np.random.default_rng(seed)
        cov_sum = np.bincount(inv, covered, minlength=n_tiles)
        cnt = np.bincount(inv, minlength=n_tiles)
        idx = rng.integers(0, n_tiles, size=(n_boot, n_tiles))
        boot_cov = cov_sum[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1.0)
        cov_lo = float(np.percentile(boot_cov, 2.5))
        cov_hi = float(np.percentile(boot_cov, 97.5))

    return {
        "nominal_coverage": float(nominal),
        "empirical_coverage": emp_cov,
        "coverage_ci_lo": cov_lo,
        "coverage_ci_hi": cov_hi,
        "mean_width": mean_w,
        "within_tolerance_gate": bool(np.isfinite(emp_cov) and abs(emp_cov - nominal) <= tol),
        "n_tiles": int(n_tiles),
        "n_obs": int(len(yt)),
    }
