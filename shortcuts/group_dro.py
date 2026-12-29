"""Group DRO (Sagawa et al. / Steinmann et al. §6.2.6) and Sample Reweighting (§6.2.7) trainer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase0.splits import assert_no_crutch_features
from shortcuts.groups import resolve_band_group_indices


class SpectralBandNet(nn.Module):
    """
    Ratio-aware 1D/tabular neural encoder honoring the AirQ SpectralNet log-ratio design
    without coordinates, place names, or per-pixel climatology.
    """

    def __init__(self, in_dim: int, spectral_cols: Sequence[int], hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.register_buffer("spectral_mask", self._build_mask(in_dim, spectral_cols))
        self.ratio = nn.Linear(in_dim, hidden)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def _build_mask(in_dim: int, spectral_cols: Sequence[int]) -> torch.Tensor:
        m = torch.zeros(in_dim, dtype=torch.bool)
        if spectral_cols:
            m[list(spectral_cols)] = True
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ratio(x))
        return self.net(h).squeeze(-1)


@dataclass
class GroupDROConfig:
    mode: Literal["erm", "reweighted", "group_dro"] = "group_dro"
    hidden_dim: int = 64
    dropout: float = 0.05
    epochs: int = 120
    batch_size: int = 64
    lr: float = 4e-3
    weight_decay: float = 5e-3  # regularized Group DRO (Sagawa et al.)
    group_eta: float = 0.05  # exponentiated-gradient step size for adversary q
    group_ema: float = 0.6  # smooth group losses before updating q
    size_adjustment_c: float = 0.05  # Sagawa C / sqrt(n_g) adjustment preventing minority collapse
    normalize_group_loss: bool = True  # scale losses by global train target variance
    brightness_jitter_std: float = 0.35  # mitigate brightness/albedo whac-a-mole (Steinmann §6.4)
    invariance_weight: float = 0.50  # counterfactual brightness invariance (Steinmann §6.2.10)
    # Pure speed options (do not alter objective/hyperparameters)
    use_amp: bool = True
    device_id: int | None = None
    use_data_parallel: bool = False
    # Opt-in method changes (default False to preserve baseline optimization)
    use_cosine_lr: bool = False
    early_stopping: bool = False
    eval_interval: int = 5
    patience: int = 15
    seed: int = 0


class GroupDROTrainer:
    """
    Trains `SpectralBandNet` under ERM, sample-reweighted ERM (§6.2.7), or Group DRO (§6.2.6)
    over `(region x climate x albedo)` groups with strict zero-crutch enforcement.
    """

    def __init__(self, config: GroupDROConfig | None = None):
        self.config = config or GroupDROConfig()
        self.history_: list[dict[str, float]] = []

    def _transform_inputs(self, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if self.spectral_cols_:
            Xf = Xf.copy()
            # Log-transform strictly positive spectral reflectances while leaving sin/cos/sun linear
            Xf[:, self.spectral_cols_] = np.log(np.maximum(Xf[:, self.spectral_cols_], 1e-4))
        return ((Xf - mu) / sd).astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Sequence[str],
        group_ids: Sequence[int],
        sample_weights: Sequence[float] | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "GroupDROTrainer":
        assert_no_crutch_features(feature_names)
        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        self.feature_names_ = list(feature_names)
        groups = resolve_band_group_indices(feature_names)
        self.spectral_cols_ = groups["all_spectral"]
        # Exclude T10 cirrus band from illumination jitter; keep B1..B12, T1, B9, T9
        # so water-vapor bands (B9/T9) cannot act as a whac-a-mole brightness leak (Steinmann §6.4).
        t10_cols = {
            i for i, nm in enumerate(feature_names) if str(nm).lower() in ("t10", "b10")
        }
        self.surface_cols_ = [c for c in self.spectral_cols_ if c not in t10_cols]
        if not self.surface_cols_:
            self.surface_cols_ = list(self.spectral_cols_)

        g_arr = np.asarray(group_ids, dtype=np.int64)
        y_arr = np.asarray(y_train, dtype=np.float32)
        w_arr = (
            np.asarray(sample_weights, dtype=np.float32)
            if sample_weights is not None
            else np.ones(len(y_arr), dtype=np.float32)
        )
        ok = np.isfinite(y_arr) & np.isfinite(X_train).all(axis=1)
        if ok.sum() < 8:
            raise ValueError("Insufficient finite rows for GroupDROTrainer")

        X_tr_raw = np.asarray(X_train[ok], dtype=np.float32)
        y_tr = y_arr[ok]
        g_tr = g_arr[ok]
        w_tr = w_arr[ok] / np.maximum(np.mean(w_arr[ok]), 1e-6)

        # Log-transform before fitting standardization stats on training fold ONLY
        X_pre = X_tr_raw.copy()
        if self.spectral_cols_:
            X_pre[:, self.spectral_cols_] = np.log(np.maximum(X_pre[:, self.spectral_cols_], 1e-4))
        self._mu = X_pre.mean(axis=0, keepdims=True)
        self._sd = np.maximum(X_pre.std(axis=0, keepdims=True), 1e-4)
        Z_tr = ((X_pre - self._mu) / self._sd).astype(np.float32)

        uniq_g, g_inv = np.unique(g_tr, return_inverse=True)
        n_groups = len(uniq_g)
        g_counts = np.bincount(g_inv, minlength=n_groups).astype(np.float32)

        # Normalize loss by global training variance so Group DRO step size is scale-invariant
        global_var = float(max(np.var(y_tr), 1e-4)) if cfg.normalize_group_loss else 1.0
        g_vars = np.full(n_groups, global_var, dtype=np.float32)

        if torch.cuda.is_available():
            dev_idx = 0 if cfg.device_id is None else int(cfg.device_id) % torch.cuda.device_count()
            dev = torch.device(f"cuda:{dev_idx}")
            torch.backends.cudnn.benchmark = True
        else:
            dev = torch.device("cpu")
        self._device = dev
        use_amp = bool(cfg.use_amp and dev.type == "cuda")
        base_model = SpectralBandNet(Z_tr.shape[1], self.spectral_cols_, cfg.hidden_dim, cfg.dropout).to(dev)
        if cfg.use_data_parallel and dev.type == "cuda" and torch.cuda.device_count() > 1:
            self._model = nn.DataParallel(base_model)
        else:
            self._model = base_model
        opt = torch.optim.AdamW(self._model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
            if cfg.use_cosine_lr
            else None
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        q = torch.full((n_groups,), 1.0 / n_groups, dtype=torch.float32, device=dev)
        ema_losses = torch.zeros(n_groups, dtype=torch.float32, device=dev)
        seen_group = torch.zeros(n_groups, dtype=torch.bool, device=dev)
        g_vars_t = torch.tensor(g_vars, dtype=torch.float32, device=dev)
        size_adj = torch.tensor(cfg.size_adjustment_c / np.sqrt(np.maximum(g_counts, 1.0)), dtype=torch.float32, device=dev)
        jitter_cols = [c for c in self.surface_cols_ if self._sd[0, c] > 0.05]
        jitter_idx_t = torch.tensor(jitter_cols, dtype=torch.long, device=dev) if jitter_cols else None
        jitter_scale = (
            torch.tensor(1.0 / self._sd[0, jitter_cols], dtype=torch.float32, device=dev)
            if jitter_cols
            else None
        )

        if dev.type == "cuda":
            Xt = torch.from_numpy(Z_tr).pin_memory().to(dev, non_blocking=True)
            yt = torch.from_numpy(y_tr).pin_memory().to(dev, non_blocking=True)
            gt = torch.from_numpy(g_inv).pin_memory().to(dev, non_blocking=True)
            wt = torch.from_numpy(w_tr).pin_memory().to(dev, non_blocking=True)
        else:
            Xt = torch.from_numpy(Z_tr).to(dev)
            yt = torch.from_numpy(y_tr).to(dev)
            gt = torch.from_numpy(g_inv).to(dev)
            wt = torch.from_numpy(w_tr).to(dev)

        Xv_t = yv_t = None
        if cfg.early_stopping and X_val is not None and y_val is not None:
            ok_v = np.isfinite(y_val) & np.isfinite(X_val).all(axis=1)
            if ok_v.sum() >= 4:
                Xv_t = torch.from_numpy(self._transform_inputs(X_val[ok_v], self._mu, self._sd)).to(dev)
                yv_t = torch.from_numpy(np.asarray(y_val[ok_v], dtype=np.float32)).to(dev)

        n_samples = len(Z_tr)
        bs = min(cfg.batch_size, n_samples)
        self.history_ = []
        best_val = float("inf")
        best_state = None
        stale_epochs = 0

        for ep in range(cfg.epochs):
            self._model.train()
            perm = rng.permutation(n_samples)
            ep_losses, ep_worst = [], []
            stepped = False

            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                xb_clean = Xt[idx]
                xb = xb_clean.clone()
                has_jit = cfg.brightness_jitter_std > 0.0 and jitter_idx_t is not None and jitter_scale is not None
                if has_jit:
                    # Multiplicative brightness in raw reflectance == uniform shift in log space
                    delta = torch.randn(len(idx), 1, device=dev) * cfg.brightness_jitter_std
                    xb[:, jitter_idx_t] = xb[:, jitter_idx_t] + delta * jitter_scale[None, :]

                yb = yt[idx]
                gb = gt[idx]
                wb = wt[idx]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_raw = self._model(xb)
                    pred_clean_raw = self._model(xb_clean) if (has_jit and cfg.invariance_weight > 0.0) else None

                # Keep loss reductions strictly in fp32 for stability
                pred = pred_raw.float()
                sq_err = (pred - yb) ** 2

                if cfg.mode == "erm":
                    loss = sq_err.mean()
                    worst = loss
                elif cfg.mode == "reweighted":
                    loss = (sq_err * wb).sum() / wb.sum().clamp(min=1e-6)
                    worst = loss
                else:
                    # Online Sagawa et al. Group DRO over active groups in mini-batch
                    grp_losses = torch.zeros(n_groups, dtype=torch.float32, device=dev)
                    active = torch.zeros(n_groups, dtype=torch.bool, device=dev)
                    for k in range(n_groups):
                        mk = gb == k
                        if mk.any():
                            wk = wb[mk]
                            raw_k = (sq_err[mk] * wk).sum() / wk.sum().clamp(min=1e-6)
                            grp_losses[k] = raw_k / g_vars_t[k]
                            active[k] = True

                    with torch.no_grad():
                        for k in range(n_groups):
                            if active[k]:
                                if seen_group[k]:
                                    ema_losses[k] = cfg.group_ema * ema_losses[k] + (1.0 - cfg.group_ema) * grp_losses[k].detach()
                                else:
                                    ema_losses[k] = grp_losses[k].detach()
                                    seen_group[k] = True
                        adj = ema_losses + size_adj
                        q = q * torch.exp(torch.where(active, cfg.group_eta * adj.clamp(max=10.0), torch.zeros_like(q)))
                        q = q / q.sum().clamp(min=1e-12)

                    # Re-normalize over active groups so gradient magnitude stays consistent
                    q_act = torch.where(active, q, torch.zeros_like(q))
                    q_act = q_act / q_act.sum().clamp(min=1e-12)
                    loss = (q_act.detach() * grp_losses).sum()
                    worst = grp_losses[active].max() if active.any() else loss

                if pred_clean_raw is not None:
                    loss = loss + cfg.invariance_weight * F.mse_loss(pred, pred_clean_raw.float()) / g_vars_t[0]

                opt.zero_grad(set_to_none=True)
                prev_scale = scaler.get_scale() if use_amp else None
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                if (not use_amp) or scaler.get_scale() >= prev_scale:
                    stepped = True
                ep_losses.append(float(loss.detach()))
                ep_worst.append(float(worst.detach()))

            if sched is not None and stepped:
                sched.step()

            self.history_.append(
                {
                    "epoch": float(ep),
                    "loss": float(np.mean(ep_losses)),
                    "worst_group_loss": float(np.max(ep_worst)),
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
        self.final_group_weights_ = q.detach().cpu().numpy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform_inputs(X, self._mu, self._sd)
        self._model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(Z), 1024):
                xb = torch.from_numpy(Z[s : s + 1024]).to(self._device)
                preds.append(self._model(xb).cpu().numpy())
        return np.concatenate(preds).astype(np.float32)
