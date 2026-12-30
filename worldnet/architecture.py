"""
Exact two-branch WorldNet architecture (from `antonioroger2/AirQ @ final-models`) adapted
for 18-band Sentinel-2 tiles (`12` L2A + `6` L1C) with strictly S2-only inputs (`Model 1`).

Zero Sentinel-5P inputs, zero MODIS inputs, zero coordinates, and zero WRI training labels.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HORIZONS_DAYS = (0, 5, 15, 30, 60, 120)
GASES = ("NO2", "SO2", "CO")  # exact band/gas order from WorldNet

# 18-band WB18 index map:
#   0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6, 6:B7, 7:B8, 8:B8A, 9:B9, 10:B11, 11:B12,
#   12:T1, 13:T9, 14:T10, 15:T2, 16:T3, 17:T4
N_BANDS_18 = 18
LAND_BAND_INDICES = (2, 3, 4, 5, 6, 7, 8, 10, 11)  # 9 red-to-SWIR bands: B3..B8A, B11, B12 (no blue, no vapor/cirrus)
BLUE_BAND_INDICES = (0, 1, 12, 15)  # B1, B2, T1, T2

LARGE_WIDTHS = (48, 96, 192)
SMALL_WIDTHS = (32, 64, 128)
DROP = 0.1


def dates_np(days: Sequence[int | str]) -> np.ndarray:
    return np.array([np.datetime64(f"{str(q)[:4]}-{str(q)[4:6]}-{str(q)[6:8]}") for q in days])


def _declination(doy: np.ndarray) -> np.ndarray:
    return np.radians(-23.44 * np.cos(2.0 * np.pi * (doy + 10.0) / 365.25))


def noon_height(lat: Sequence[float] | np.ndarray, doy: np.ndarray) -> np.ndarray:
    la = np.radians(np.asarray(lat, dtype=np.float64))
    de = _declination(doy)
    return np.degrees(np.arcsin(np.clip(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de), -1.0, 1.0)))


def day_length(lat: Sequence[float] | np.ndarray, doy: np.ndarray) -> np.ndarray:
    la = np.radians(np.asarray(lat, dtype=np.float64))
    de = _declination(doy)
    return 24.0 / np.pi * np.arccos(np.clip(-np.tan(la) * np.tan(de), -1.0, 1.0))


def sun_inputs(sun: Sequence[float], lat: Sequence[float], days: Sequence[int | str]) -> np.ndarray:
    """Four solar-geometry features (overpass sun elevation, day length, trend, seasonal noon anomaly)."""
    d = dates_np(days)
    doy = (d - d.astype("datetime64[Y]")).astype(int) + 1
    la = np.asarray(lat, dtype=np.float64)
    year_mean = noon_height(la[:, None], np.arange(1, 366)[None, :]).mean(axis=1)
    return np.stack(
        [
            np.nan_to_num(np.asarray(sun, dtype=np.float64), nan=50.0) / 45.0 - 1.0,
            (day_length(la, doy) - 12.0) / 4.0,
            (day_length(la, doy + 5) - day_length(la, doy - 5)) / 0.5,
            (noon_height(la, doy) - year_mean) / 20.0,
        ],
        axis=1,
    ).astype(np.float32)


def to_scale(Y_scaled_units: np.ndarray | torch.Tensor, lib=np) -> np.ndarray | torch.Tensor:
    """Map [umol/m2 NO2, umol/m2 SO2, mmol/m2 CO] onto WorldNet normalized training scale."""
    no2 = lib.arcsinh(Y_scaled_units[:, :, 0] / 10.0)
    so2 = Y_scaled_units[:, :, 1] / 150.0
    co = (Y_scaled_units[:, :, 2] - 32.0) / 10.0
    out = lib.stack([no2, so2, co], 2)
    return out.clip(-12.0, 12.0) if lib is np else out.clamp(-12.0, 12.0)


def from_scale(Y_train_scale: np.ndarray) -> np.ndarray:
    """Inverse of `to_scale` back into [umol/m2 NO2, umol/m2 SO2, mmol/m2 CO]."""
    out = np.empty_like(Y_train_scale, dtype=np.float64)
    out[:, :, 0] = 10.0 * np.sinh(Y_train_scale[:, :, 0])
    out[:, :, 1] = 150.0 * Y_train_scale[:, :, 1]
    out[:, :, 2] = 10.0 * Y_train_scale[:, :, 2] + 32.0
    return out


class Block(nn.Module):
    """Depthwise Conv2d + GroupNorm(1) + 1x1 inverted bottleneck (3C) + LayerScale gamma + Dropout2d."""

    def __init__(self, c: int, k: int = 7, d: int = 1, dropout: float = DROP):
        super().__init__()
        self.a = nn.Conv2d(c, c, k, padding=d * (k // 2), dilation=d, groups=c)
        self.n = nn.GroupNorm(1, c)
        self.b = nn.Conv2d(c, 3 * c, 1)
        self.c = nn.Conv2d(3 * c, c, 1)
        self.g = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.d = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.d(self.g * self.c(F.gelu(self.b(self.n(self.a(x))))))


class Encoder(nn.Module):
    """
    80x80 spectral mixing (1x1 convs -> mask -> 40x40 -> 20x20 blocks) fused with
    4x4 sub-cell mean/spread and 20x20 cell-feature tensor -> dilated 20x20 context blocks.
    """

    def __init__(self, bands: int, cell_numbers: int, widths: Sequence[int] = LARGE_WIDTHS):
        super().__init__()
        w0, w1, w2 = widths
        self.mix = nn.Sequential(
            nn.Conv2d(bands, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, w0, 1),
        )
        self.d1 = nn.Sequential(nn.Conv2d(w0 + 1, w1, 2, 2), Block(w1), Block(w1))
        self.d2 = nn.Sequential(nn.Conv2d(w1, w2, 2, 2), Block(w2), Block(w2))
        self.px = nn.Conv2d(2 * w0, w2, 1)
        self.cell = nn.Sequential(nn.Conv2d(cell_numbers, w2, 1), nn.GELU(), nn.Conv2d(w2, w2, 1))
        self.ctx = nn.Sequential(Block(w2, 5, 1), Block(w2, 5, 2), Block(w2, 5, 3))
        self.gl = nn.Conv2d(w2, w2, 1)
        self.out = nn.GroupNorm(1, w2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        h = self.mix(x) * mask
        k = F.avg_pool2d(mask, 4).clamp(min=0.05)
        mean = F.avg_pool2d(h, 4) / k
        spread = (F.avg_pool2d(h.float() ** 2, 4) / k - mean.float() ** 2).clamp(min=0.0).add(1e-4).sqrt()
        z = self.d2(self.d1(torch.cat([h, mask], 1))) + self.px(torch.cat([mean, spread], 1)) + self.cell(cell)
        return self.out(self.ctx(z + self.gl(z.mean((2, 3), keepdim=True))))


class WorldNet(nn.Module):
    """
    Two-branch residual convolutional forecaster (Model 1: Sentinel-2 + sun only).

    - Land branch (`u`): 9 red-to-SWIR bands + non-blue cell/fine context -> `y_land`.
    - Full branch (`v`): all 18 bands + full cell/fine context + `stop-grad(u)` -> residual `r` & log-var.
    - Output: `(y_land, y_total = stop_grad(y_land) + r, log_var)` with shape `(B, 6, 3, 20, 20)`.
    """

    def __init__(
        self,
        n_bands: int = N_BANDS_18,
        land_idx: Sequence[int] = LAND_BAND_INDICES,
        n_fine_full: int = 36,
        n_fine_land: int = 18,
        fine_land_idx: Sequence[int] | None = None,
        widths: Sequence[int] = LARGE_WIDTHS,
    ):
        super().__init__()
        self.land_idx = tuple(int(i) for i in land_idx)
        self.fine_land_idx = tuple(fine_land_idx) if fine_land_idx is not None else tuple(range(n_fine_land))
        n_land = len(self.land_idx)
        # Per-band cell features: cell_mean, intra_spread S, Hm, Hs, Hd (5 per band) + hok + clear + fine + fok
        self.land = Encoder(n_land, 5 * n_land + 2 + len(self.fine_land_idx) + 1, widths)
        self.full = Encoder(n_bands, 5 * n_bands + 2 + n_fine_full + 1, widths)
        w2 = widths[2]

        def _head(in_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c + 4, 160, 1),
                nn.GELU(),
                nn.Dropout2d(DROP),
                nn.Conv2d(160, 36, 1),  # 2 (mean, log_var) * 6 leads * 3 gases
            )

        self.hl = _head(w2)
        self.hf = _head(2 * w2)

    def encode_branches(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(u_land, v_full)` 20x20 feature maps without head projections."""
        def _cell_feats(idx: Sequence[int]) -> list[torch.Tensor]:
            idx_l = list(idx)
            return [b[k][:, idx_l] for k in ("cell", "S", "Hm", "Hs", "Hd")] + [b["hok"], b["clear"]]

        c_land = torch.cat(_cell_feats(self.land_idx) + [b["F"][:, list(self.fine_land_idx)], b["fok"]], 1)
        c_full = torch.cat(_cell_feats(range(b["x"].shape[1])) + [b["F"], b["fok"]], 1)

        u = self.land(b["x"][:, list(self.land_idx)], b["m"], c_land)
        v = self.full(b["x"], b["m"], c_full)
        return u, v

    def forward(
        self,
        b: dict[str, torch.Tensor],
        return_v: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        sun = b["sun"][:, :, None, None].expand(-1, -1, 20, 20)
        u, v = self.encode_branches(b)

        land_out = self.hl(torch.cat([u, sun], 1)).view(-1, 2, 6, 3, 20, 20)
        rest_out = self.hf(torch.cat([u.detach(), v, sun], 1)).view(-1, 2, 6, 3, 20, 20)
        y_land = land_out[:, 0]
        y_total = y_land.detach() + rest_out[:, 0]
        log_var = rest_out[:, 1]
        out = (y_land, y_total, log_var)
        return (out, v) if return_v else out


def worldnet_loss(
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    y: torch.Tensor,
    b: dict[str, torch.Tensor],
    st: dict[str, torch.Tensor],
    land_loss_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L = MSE(y_hat) + land_loss_weight * MSE(y_land) + 0.05 * heteroscedastic NLL."""
    land, total, lv = (q.float() for q in out)
    finite = torch.isfinite(y).float()
    y_norm = (torch.nan_to_num(y).clamp(st["lo"], st["hi"]) - st["ym"]) / st["ys"]
    day_w = torch.ones_like(y_norm[:, :, :, :1, :1])
    if "wso2" in b:
        day_w[:, :, 1, 0, 0] = b["wso2"]
    w = finite * b["wt"][:, :, None] * day_w
    n = w.sum((0, 3, 4)).clamp(min=1.0)
    mse = lambda p: (((p - y_norm) ** 2 * w).sum((0, 3, 4)) / n).mean()
    lv = lv.clamp(-6.0, 4.0)
    nll = ((((total.detach() - y_norm) ** 2) * torch.exp(-lv) + lv) * w).sum((0, 3, 4)) / n
    total_mse = mse(total)
    loss = total_mse + (float(land_loss_weight) * mse(land) if land_loss_weight > 0.0 else 0.0) + 0.05 * nll.mean()
    return loss, total_mse.detach()
