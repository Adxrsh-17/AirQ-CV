"""
Causal tile-tensor & tabular builder converting merged `w_*.npz` files (`320x320`, 18 bands)
into `WorldNet` inputs (`80x80` images, `20x20` cell spread `S`, causal 3-year past `Hm/Hs`,
causal 343 m spatial detail `F`, solar inputs `sun`, and scaled S5P `[NO2, SO2, CO]` targets).

Strictly preserves:
  - NO coordinates, place names, or S5P/MODIS/WRI inputs (`Model 1` S2-only)
  - Strict causal past history (only strictly older dates `< day_i` with `>= 3` scenes)
  - Strict 0.50 joint-valid sub-cell masking (`SCL in {4,5,6,7}` and all 18 bands `> 0`)
  - Tile-level uncertainty & strict development-only country guards
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import re
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn.functional as F

from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    FIXED_VAL_COUNTRIES,
    build_split_assignments,
    label_cutoff_mask,
    label_cutoff_rule_dict,
    validate_strict_locked_splits,
)
from worldnet.architecture import (
    BLUE_BAND_INDICES,
    GASES,
    HORIZONS_DAYS,
    LAND_BAND_INDICES,
    N_BANDS_18,
    dates_np,
    day_length,
    noon_height,
    sun_inputs,
    to_scale,
)

# Re-ordered S5P columns: w_*.npz stores [NO2, SO2, CO] in [mol/m2] with leads [0, 5, 15, 30, 60, 120]
S5P_SCALE_UMOL_MMOL = np.array([1e6, 1e6, 1e3], dtype=np.float64)
PAST_DAYS = 1095
PAST_LEAST = 3
MIN_CELL_CLEAR_FRAC = 0.50


def _block_mean_and_spread(
    X320: np.ndarray,
    scl320: np.ndarray,
    min_cell_valid_frac: float = MIN_CELL_CLEAR_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pool (T, 18, 320, 320) -> X80 (T, 18, 80, 80 uint16), S20 (T, 18, 20, 20 float32 log-std),
    and C20 (T, 20, 20 uint8 clear pixel count 0..16 out of 80x80 subgrid, zeroed if < min_cell_valid_frac).
    """
    T, C, H, W = X320.shape
    assert H == 320 and W == 320, f"Expected 320x320 raw tensor, got {X320.shape}"
    clear320 = np.isin(scl320, (4, 5, 6, 7)) & np.all(X320 > 0, axis=1)

    # 80x80 image: 4x4 block average over jointly valid 343m pixels
    vb80 = clear320.reshape(T, 80, 4, 80, 4)
    cnt80 = vb80.sum(axis=(2, 4))  # (T, 80, 80), 0..16
    xb80 = X320.astype(np.float32).reshape(T, C, 80, 4, 80, 4)
    num80 = np.where(vb80[:, None, :, :, :, :], xb80, 0.0).sum(axis=(3, 5))
    mean80 = np.where(cnt80[:, None, :, :] >= 8, num80 / np.maximum(cnt80[:, None, :, :], 1), 0.0)
    # Scale uint16 by keeping original DN (clamped <= 30000); WorldNet divides by 40000 inside to_gpu
    X80 = np.rint(np.clip(mean80, 0.0, 40000.0)).astype(np.uint16)

    # 20x20 intra-cell log-reflectance spread S over all valid 343m pixels (16x16=256 pixels/cell)
    vb20 = clear320.reshape(T, 20, 16, 20, 16)
    cnt20_px = vb20.sum(axis=(2, 4))
    logX = np.log(np.maximum(X320.astype(np.float32), 1.0) / 40000.0).reshape(T, C, 20, 16, 20, 16)
    m_cell = vb20[:, None, :, :, :, :]
    mu20 = np.where(m_cell, logX, 0.0).sum(axis=(3, 5)) / np.maximum(cnt20_px[:, None, :, :], 1)
    diff2 = np.where(m_cell, (logX - mu20[:, :, :, None, :, None]) ** 2, 0.0).sum(axis=(3, 5))
    S20 = np.where(cnt20_px[:, None, :, :] >= 128, np.sqrt(np.maximum(diff2 / np.maximum(cnt20_px[:, None, :, :], 1), 0.0)), 0.0).astype(np.float32)

    # C20: number of valid 80x80 super-pixels in each 20x20 cell (0..16), gated at >= min_cell_valid_frac of 256 pixels
    valid_80 = (cnt80 >= 8).reshape(T, 20, 4, 20, 4).sum(axis=(2, 4))
    keep_cell = (cnt20_px.astype(np.float32) / 256.0) >= float(min_cell_valid_frac)
    C20 = np.where(keep_cell, valid_80, 0).astype(np.uint8)
    return X80, S20, C20


def _causal_fine_detail_from_320(
    X320: np.ndarray,
    scl320: np.ndarray,
    day_arr: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Build leakage-free 343 m static land-morphology detail map (36 channels x 20 x 20) from the
    earliest 2 clearest dates of the tile (`fine_last` cutoff enforces strictly `day > fine_last`).

    Channels [0..17]  = strictly red/NIR/SWIR/vapor (NO blue) mean gradient + IQ spread -> `DETAIL_LAND`
    Channels [18..35] = blue/aerosol & full-band fine spatial heterogeneity -> `full` branch only
    """
    T, C, H, W = X320.shape
    clear = np.isin(scl320, (4, 5, 6, 7)) & np.all(X320 > 0, axis=1)
    clear_frac = clear.mean(axis=(1, 2))
    # Sort earliest half chronologically & pick up to 2 clearest early scenes
    n_early = max(2, T // 3)
    order_t = np.argsort(day_arr)[:n_early]
    best = sorted(order_t.tolist(), key=lambda i: -round(float(clear_frac[i]), 2))[:2]
    fine_last = int(max(day_arr[i] for i in best))

    # Compute local 343m spatial gradient magnitude per band on those earliest scenes
    L = np.log(np.maximum(X320[best].astype(np.float32), 1.0) / 40000.0)
    ok = clear[best]
    gx = np.abs(np.diff(L, axis=-1, prepend=L[..., :1]))
    gy = np.abs(np.diff(L, axis=-2, prepend=L[..., :1, :]))
    grad = np.sqrt(0.5 * (gx ** 2 + gy ** 2))  # (<=2, 18, 320, 320)

    L_b = L.reshape(len(best), C, 20, 16, 20, 16)
    G_b = grad.reshape(len(best), C, 20, 16, 20, 16)
    m_b = ok.reshape(len(best), 1, 20, 16, 20, 16)
    cnt = m_b.sum(axis=(0, 3, 5))  # (1, 20, 20)
    grad_mean = np.where(m_b, G_b, 0.0).sum(axis=(0, 3, 5)) / np.maximum(cnt, 1)
    p90 = np.nanpercentile(np.where(m_b, L_b, np.nan), 90, axis=(0, 3, 5))
    p10 = np.nanpercentile(np.where(m_b, L_b, np.nan), 10, axis=(0, 3, 5))
    iqr = np.nan_to_num(p90 - p10, nan=0.0)

    # First 18 channels strictly non-blue (9 land bands * 2 stats = 18 channels); next 18 channels remaining/blue bands
    other_idx = [i for i in range(C) if i not in LAND_BAND_INDICES]  # 9 bands
    F_land = np.concatenate([grad_mean[list(LAND_BAND_INDICES)], iqr[list(LAND_BAND_INDICES)]], axis=0)  # (18, 20, 20)
    F_other = np.concatenate([grad_mean[other_idx], iqr[other_idx]], axis=0)  # (18, 20, 20)
    F = np.concatenate([F_land, F_other], axis=0).astype(np.float32)
    valid_cells = cnt[0] >= 64
    F[:, ~valid_cells] = np.nan
    return F, fine_last


def causal_history(
    L80_20: np.ndarray,
    d: np.ndarray,
    use: np.ndarray,
    days_window: int = PAST_DAYS,
    least: int = PAST_LEAST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal past-3-years median & std strictly over dates `< d[i]` (`>= least` clear overpasses)."""
    med = np.full(L80_20.shape, np.nan, dtype=np.float32)
    sd = np.full(L80_20.shape, np.nan, dtype=np.float32)
    n_past = np.zeros(len(d), dtype=np.int16)
    for i in range(len(d)):
        h = np.where((d < d[i]) & (d >= d[i] - np.timedelta64(days_window, "D")) & use)[0]
        n_past[i] = len(h)
        if len(h) >= least:
            med[i] = np.nanmedian(L80_20[h], axis=0)
            sd[i] = np.nanstd(L80_20[h], axis=0)
    return med, sd, n_past


def _classify_source_tier(path: str) -> str:
    low = path.replace("\\", "/").lower()
    m = re.search(r"exp500[-_](\d{2})", low)
    if m:
        return "exp500_first20" if int(m.group(1)) < 20 else "exp500_last20"
    if "pilot" in low:
        return "pilot"
    return "other"


def apply_dev_label_cutoff(
    ds: dict[str, Any],
    cutoff_date: dt.date = dt.date(2024, 12, 31),
    leads_days: Sequence[int] = HORIZONS_DAYS,
) -> dict[str, Any]:
    """
    Mask `ds["Y"]` in-place per `(scene, lead)` using real calendar dates:
      - lead 0:      image_date <= cutoff_date
      - other leads: image_date + timedelta(days=lead + 2) <= cutoff_date
    Returns exact masked scene & valid-cell counts per lead and gas.
    """
    valid_mask = label_cutoff_mask(ds["days"], leads_days=leads_days, cutoff_date=cutoff_date)
    clear = ds["C"] > 0
    per_lead_rows: list[dict[str, Any]] = []
    total_masked_cells = 0

    for h_idx, h_days in enumerate(leads_days):
        keep_sc = valid_mask[:, h_idx]
        drop_sc = ~keep_sc
        n_scenes_masked = int(drop_sc.sum())
        row: dict[str, Any] = {
            "lead_days": int(h_days),
            "n_scenes_total": int(len(ds["days"])),
            "n_scenes_kept": int(keep_sc.sum()),
            "n_scenes_masked": n_scenes_masked,
        }
        for g_idx, g_name in enumerate(GASES):
            if n_scenes_masked > 0:
                y_drop = ds["Y"][drop_sc, h_idx, g_idx]
                c_drop = clear[drop_sc]
                n_masked_cells = int((c_drop & np.isfinite(y_drop)).sum())
            else:
                n_masked_cells = 0
            row[f"n_cells_masked_{g_name}"] = n_masked_cells
            total_masked_cells += n_masked_cells

        if n_scenes_masked > 0:
            ds["Y"][drop_sc, h_idx, :, :, :] = np.nan
        per_lead_rows.append(row)

    rule = label_cutoff_rule_dict(cutoff_date)
    ds["label_cutoff_mask"] = valid_mask
    ds["label_cutoff_rule"] = rule
    return {
        "rule": rule,
        "per_lead": per_lead_rows,
        "total_masked_cell_gas_entries": int(total_masked_cells),
    }


def _around_5x5(a: np.ndarray, r: int = 2) -> np.ndarray:
    """Mean of the (2r+1)^2 spatial cells around each cell (5x5 = 27.5 km neighborhood)."""
    p = lambda q: np.cumsum(np.cumsum(np.pad(q, ((0, 0), (0, 0), (r + 1, r), (r + 1, r))), -1), -2)
    w = 2 * r + 1
    g = lambda c: c[..., w:, w:] - c[..., :-w, w:] - c[..., w:, :-w] + c[..., :-w, :-w]
    f = np.isfinite(a)
    return (g(p(np.where(f, a, 0.0))) / np.maximum(g(p(f.astype(np.float64))), 1e-9)).astype(np.float32)


def load_worldnet_dataset_from_tiles(
    tile_dirs: Sequence[str],
    exclude_countries: Sequence[str] = ("IND",),
    include_countries: Sequence[str] | None = None,
    curve_dates: int | None = None,
    min_cell_valid_frac: float = MIN_CELL_CLEAR_FRAC,
) -> dict[str, Any]:
    """
    Two-pass preallocated loader converting `w_*.npz` tiles into causal WorldNet tensors
    with zero list+concatenate duplication and without storing a multi-GB `lgbm_X` tensor.
    Steady RAM for ~444 tiles (~24.7k scenes) is ~8.5 GB (peak < 9 GB).
    """
    files: list[str] = []
    seen_names: set[str] = set()
    for root in tile_dirs:
        if not root or not os.path.isdir(root):
            continue
        for fp in sorted(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True)):
            bn = os.path.basename(fp)
            if bn not in seen_names:
                seen_names.add(bn)
                files.append(fp)

    excl = {str(c).upper() for c in exclude_countries}
    incl = {str(c).upper() for c in include_countries} if include_countries is not None else None

    # Pass 1: lightweight header-only scan to get exact kept files & preallocation shape
    kept_specs: list[tuple[str, str, str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    total_scenes = 0
    for fp in files:
        with np.load(fp, allow_pickle=False) as z:
            ctry = str(z["country"]).upper()
            if ctry in excl or (incl is not None and ctry not in incl):
                continue
            days = np.asarray(z["day"], dtype=np.int64)
            tiers = np.asarray(z["curve_tier"], dtype=np.int16) if "curve_tier" in z else np.full(len(days), 60, np.int16)
            keep_t = (tiers <= int(curve_dates)) if curve_dates is not None else np.ones(len(days), dtype=bool)
            if keep_t.sum() < 4:
                continue
            order = np.argsort(days[keep_t])
            src_tier = _classify_source_tier(fp)
            kind_v = str(z["kind"]) if "kind" in z else ""
            kept_specs.append((fp, ctry, kind_v, src_tier, keep_t, order, days[keep_t][order]))
            total_scenes += int(keep_t.sum())

    if total_scenes == 0:
        raise ValueError("No valid tiles loaded.")

    n_places = len(kept_specs)
    X_arr = np.empty((total_scenes, N_BANDS_18, 80, 80), dtype=np.uint16)
    S_arr = np.empty((total_scenes, N_BANDS_18, 20, 20), dtype=np.float32)
    C_arr = np.empty((total_scenes, 20, 20), dtype=np.uint8)
    Y_arr = np.empty((total_scenes, 6, 3, 20, 20), dtype=np.float32)
    L20_arr = np.empty((total_scenes, N_BANDS_18, 20, 20), dtype=np.float16)
    Hm_arr = np.empty((total_scenes, N_BANDS_18, 20, 20), dtype=np.float16)
    Hs_arr = np.empty((total_scenes, N_BANDS_18, 20, 20), dtype=np.float16)
    F_arr = np.empty((n_places, 36, 20, 20), dtype=np.float32)
    fine_ok_arr = np.empty((total_scenes,), dtype=bool)
    sun_arr = np.empty((total_scenes, 4), dtype=np.float32)
    place_arr = np.empty((total_scenes,), dtype=np.int32)
    ctry_arr = np.empty((total_scenes,), dtype="<U8")
    kind_arr = np.empty((total_scenes,), dtype="<U16")
    tname_arr = np.empty((total_scenes,), dtype="<U24")
    lat_arr = np.empty((total_scenes,), dtype=np.float64)
    lon_arr = np.empty((total_scenes,), dtype=np.float64)
    day_arr = np.empty((total_scenes,), dtype=np.int64)
    tier_arr = np.empty((total_scenes,), dtype=np.int16)
    src_tier_arr = np.empty((total_scenes,), dtype="<U16")
    tile_meta: list[dict[str, Any]] = []

    # Pass 2: fill preallocated arrays one tile at a time (zero temporary concat copies)
    pos = 0
    for p_idx, (fp, ctry, kind_v, src_tier, keep_t, order, days_t) in enumerate(kept_specs):
        T_t = len(days_t)
        sl = slice(pos, pos + T_t)
        tname = os.path.basename(fp)[2:-4]
        with np.load(fp, allow_pickle=False) as z:
            X320 = z["X"][keep_t][order]
            scl320 = z["scl"][keep_t][order]
            Y_raw = z["Y"][keep_t][order].astype(np.float32) * S5P_SCALE_UMOL_MMOL[None, None, :, None, None]
            tiers_t = (np.asarray(z["curve_tier"], dtype=np.int16) if "curve_tier" in z else np.full(len(keep_t), 60, np.int16))[keep_t][order]
            sun_t = z["sun"][keep_t][order] if "sun" in z else np.full(T_t, 50.0, dtype=np.float32)
            lat_v = float(z["lat"])
            lon_v = float(z["lon"])

        X80, S20, C20 = _block_mean_and_spread(X320, scl320, min_cell_valid_frac=min_cell_valid_frac)
        m80 = (X80 > 0).all(axis=1, keepdims=True)
        x80_log = np.where(m80, np.log(np.maximum(X80.astype(np.float32), 1.0) / 40000.0), np.nan)
        k20 = m80.reshape(T_t, 1, 20, 4, 20, 4).sum(axis=(3, 5))
        L20 = np.where(
            k20 >= 8,
            np.nansum(np.where(m80, x80_log, 0.0).reshape(T_t, N_BANDS_18, 20, 4, 20, 4), axis=(3, 5)) / np.maximum(k20, 1),
            np.nan,
        ).astype(np.float32)

        use_img = (C20 > 0).mean(axis=(1, 2)) >= 0.25
        Hm, Hs, _ = causal_history(L20, dates_np(days_t), use_img)
        F_map, fine_last = _causal_fine_detail_from_320(X320, scl320, days_t)
        sun_mat = sun_inputs(sun_t, np.full(T_t, lat_v), days_t)
        valid_cell = C20 > 0

        X_arr[sl] = X80
        S_arr[sl] = S20
        C_arr[sl] = C20
        Y_arr[sl] = np.where(valid_cell[:, None, None, :, :], Y_raw, np.nan)
        L20_arr[sl] = L20.astype(np.float16)
        Hm_arr[sl] = Hm.astype(np.float16)
        Hs_arr[sl] = Hs.astype(np.float16)
        F_arr[p_idx] = F_map
        fine_ok_arr[sl] = days_t > fine_last
        sun_arr[sl] = sun_mat
        place_arr[sl] = p_idx
        ctry_arr[sl] = ctry
        kind_arr[sl] = kind_v
        tname_arr[sl] = tname
        lat_arr[sl] = lat_v
        lon_arr[sl] = lon_v
        day_arr[sl] = days_t
        tier_arr[sl] = tiers_t
        src_tier_arr[sl] = src_tier
        tile_meta.append({"place": p_idx, "tile": tname, "country": ctry, "kind": kind_v, "source_tier": src_tier, "lat": lat_v, "lon": lon_v, "n_dates": T_t})
        pos += T_t

    return {
        "X": X_arr,
        "S": S_arr,
        "C": C_arr,
        "Y": Y_arr,
        "L20": L20_arr,
        "Hm": Hm_arr,
        "Hs": Hs_arr,
        "F": F_arr,
        "fine_ok": fine_ok_arr,
        "sun": sun_arr,
        "place": place_arr,
        "countries": ctry_arr,
        "kinds": kind_arr,
        "tile_ids": tname_arr,
        "lat": lat_arr,
        "lon": lon_arr,
        "days": day_arr,
        "curve_tier": tier_arr,
        "source_tiers": src_tier_arr,
        "tile_meta": tile_meta,
    }


def build_batch(ds: dict[str, Any], idx: np.ndarray, st: dict[str, torch.Tensor], dev: torch.device | str, train: bool, rng: np.random.Generator | None = None, hide_past: np.ndarray | None = None, label_cutoff_date: dt.date | None = dt.date(2024, 12, 31)) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Convert image indices `idx` into normalized GPU tensors matching `WorldNet`."""
    X_u16 = ds["X"][idx].astype(np.float32)
    X_t = torch.from_numpy(X_u16).to(dev, non_blocking=True)
    m = (X_t > 0).all(1, keepdim=True).float()
    x = ((X_t.clamp(min=1.0) / 40000.0).log() - st["xm"]) / st["xs"] * m
    k = F.avg_pool2d(m, 4)
    has = (k > 0).float()
    cell = F.avg_pool2d(x, 4) / k.clamp(min=0.05)

    S_t = torch.from_numpy(ds["S"][idx]).to(dev, non_blocking=True)
    S_norm = (S_t - st["sm"]) / st["ss"]
    Hm_t = torch.from_numpy(ds["Hm"][idx].astype(np.float32)).to(dev, non_blocking=True)
    Hs_t = torch.from_numpy(ds["Hs"][idx].astype(np.float32)).to(dev, non_blocking=True)
    Hm = (Hm_t - st["xm"]) / st["xs"]
    Hs = (Hs_t - st["hm"]) / st["hs"]
    ok_past = (torch.isfinite(Hm).all(1, keepdim=True) & torch.isfinite(Hs).all(1, keepdim=True)).float()
    if hide_past is not None:
        ok_past = ok_past * (~torch.from_numpy(hide_past).to(dev)).float()[:, None, None, None]
    Hm = torch.nan_to_num(Hm) * ok_past
    Hs = torch.nan_to_num(Hs) * ok_past

    C_t = torch.from_numpy(ds["C"][idx].astype(np.float32)).to(dev, non_blocking=True)[:, None, :, :]
    clear = C_t / 16.0
    p_ids = ds["place"][idx]
    F_raw = ds["F"][p_ids].copy()
    F_raw[~ds["fine_ok"][idx]] = np.nan
    D_t = torch.from_numpy(F_raw).to(dev, non_blocking=True)
    fok = torch.isfinite(D_t).all(1, keepdim=True).float()
    if train:
        fok = fok * (torch.rand(len(D_t), 1, 1, 1, device=dev) > 0.2).float()
    F_norm = ((torch.nan_to_num(D_t) - st["fm"]) / st["fs"]).clamp(-8.0, 8.0) * fok

    b = {
        "x": x,
        "m": m,
        "cell": cell.clamp(-8.0, 8.0),
        "S": S_norm.clamp(-8.0, 8.0) * has,
        "Hm": Hm.clamp(-8.0, 8.0),
        "Hs": Hs.clamp(-8.0, 8.0),
        "Hd": (cell - Hm).clamp(-8.0, 8.0) * ok_past * has,
        "hok": ok_past,
        "clear": clear,
        "sun": torch.from_numpy(ds["sun"][idx]).to(dev, non_blocking=True),
        "F": F_norm,
        "fok": fok,
        "wt": clear.clamp(0.1, 1.0) * has,
    }
    Y_np = ds["Y"][idx].astype(np.float32, copy=True)
    if label_cutoff_date is not None:
        m_cut = label_cutoff_mask(ds["days"][idx], leads_days=HORIZONS_DAYS, cutoff_date=label_cutoff_date)
        for h_idx in range(Y_np.shape[1]):
            drop_h = ~m_cut[:, h_idx]
            if np.any(drop_h):
                Y_np[drop_h, h_idx, :, :, :] = np.nan
    Y_t = to_scale(torch.from_numpy(Y_np).to(dev, non_blocking=True), lib=torch)

    if train and rng is not None:
        rot_k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        shift = float(rng.normal(0.0, 0.07)) if rng.random() < 0.5 else 0.0
        if shift != 0.0:
            sh = shift / st["xs"]
            b["x"] = b["x"] + sh * b["m"]
            b["cell"] = b["cell"] + sh * (b["clear"] > 0).float()
            b["Hm"] = b["Hm"] + sh * b["hok"]
        turn = lambda q: torch.rot90(q.flip(-1) if flip else q, rot_k, (-2, -1))
        b = {n: turn(v) if v.dim() == 4 else v for n, v in b.items()}
        Y_t = turn(Y_t)
    return b, Y_t


def compute_train_stats(ds: dict[str, Any], tr_idx: np.ndarray, dev: torch.device | str, label_cutoff_date: dt.date | None = dt.date(2024, 12, 31)) -> dict[str, torch.Tensor]:
    """Fit input/output standardization statistics strictly on training rows (`tr_idx`)."""
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(tr_idx, min(800, len(tr_idx)), replace=False))
    X = ds["X"][pick].astype(np.float32)
    x = np.where((X > 0).all(1, keepdims=True), np.log(np.maximum(X, 1.0) / 40000.0), np.nan)
    S = np.where(ds["C"][pick][:, None, :, :] > 0, ds["S"][pick], np.nan)
    Hs = np.where(ds["C"][pick][:, None, :, :] > 0, ds["Hs"][pick].astype(np.float32), np.nan)
    band = lambda v: (
        np.nan_to_num(np.nanmean(v, (0, 2, 3)), nan=0.0)[None, :, None, None],
        np.nan_to_num(np.nanstd(v, (0, 2, 3)), nan=1.0)[None, :, None, None] + 1e-3,
    )
    xm, xs = band(x)
    sm, ss = band(S)
    hm, hs = band(Hs)

    Y_raw = ds["Y"][pick].astype(np.float32, copy=True)
    if label_cutoff_date is not None:
        m_cut = label_cutoff_mask(ds["days"][pick], leads_days=HORIZONS_DAYS, cutoff_date=label_cutoff_date)
        for h_idx in range(Y_raw.shape[1]):
            drop_h = ~m_cut[:, h_idx]
            if np.any(drop_h):
                Y_raw[drop_h, h_idx, :, :, :] = np.nan
    Y = to_scale(Y_raw, lib=np)
    lo = np.nan_to_num(np.nanpercentile(Y, 0.2, axis=(0, 3, 4)), nan=-12.0)[None, :, :, None, None]
    hi = np.nan_to_num(np.nanpercentile(Y, 99.8, axis=(0, 3, 4)), nan=12.0)[None, :, :, None, None]
    Yc = np.clip(Y, lo, hi)
    ym = np.nan_to_num(np.nanmean(Yc, axis=(0, 3, 4)), nan=0.0)[None, :, :, None, None]
    ys = np.nan_to_num(np.nanstd(Yc, axis=(0, 3, 4)), nan=1.0)[None, :, :, None, None] + 1e-3

    f = ds["F"][np.unique(ds["place"][pick])]
    fm = np.nan_to_num(np.nanmean(f, (0, 2, 3)), nan=0.0)[None, :, None, None]
    fs = np.nan_to_num(np.nanstd(f, (0, 2, 3)), nan=1.0)[None, :, None, None] + 1e-3

    arrs = dict(xm=xm, xs=xs, sm=sm, ss=ss, hm=hm, hs=hs, lo=lo, hi=hi, ym=ym, ys=ys, fm=fm, fs=fs)
    return {k: torch.from_numpy(np.asarray(v, np.float32)).to(dev) for k, v in arrs.items()}
