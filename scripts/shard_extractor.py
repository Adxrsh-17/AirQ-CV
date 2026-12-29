#!/usr/bin/env python3
"""
Sharded, incremental, resumable CPU extractor runner for AirQ-CV.

Supports 6 serial-safe CPU shards (< 9h wall time with max_workers=1):
  - 4 pilot non-IND shards (`pilot_0`..`pilot_3`, 25 tiles/shard = 100 total)
  - 2 locked IND shards (`locked_ind_0`..`locked_ind_1`, 29 places/shard = 58 total)

Every shard:
  1. Resumes cleanly across restarts (`shard_state_*.json` + existing `w_*.npz`),
     never repeating already-completed places or tiles.
  2. Saves raw `w_*.npz`, state checkpoint, tile CSV, and failure CSV after EVERY tile.
  3. Runs serially (`max_workers=1` default) inside an 8.25h safe budget (< 9h Kaggle limit).
  4. Packs `subcells_5500m.npz` with `min_valid_frac=0.50` joint masking and
     `plume_tiles_343m.npz` restricted strictly to the pre-fixed plume tile list.
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Sequence

import numpy as np

from scripts.extract_subcell_cache import (
    DEFAULT_MIN_VALID_FRAC,
    FIXED_PLUME_LOCKED_IND_TILES,
    FIXED_PLUME_PILOT_TILES,
    build_cache_bundle,
)

PILOT_SHARDS = 6
LOCKED_IND_SHARDS = 4
MAX_PILOT_TILES = 100
DEFAULT_MAX_HOURS = 8.25
PERMANENT_SKIP_PREFIXES = ("only ", "duplicate tile")


def get_shard_place_indices(
    pl: Sequence[tuple],
    mode: str,
    shard: int,
    shards: int | None = None,
    max_pilot_tiles: int = MAX_PILOT_TILES,
) -> list[int]:
    """Return deterministic place indices assigned to a single shard."""
    if mode == "pilot":
        n_shards = shards or PILOT_SHARDS
        if not (0 <= shard < n_shards):
            raise ValueError(f"pilot shard must be in [0, {n_shards - 1}], got {shard}")
        perm = np.random.default_rng(1).permutation(np.arange(16, len(pl)))
        non_ind = [int(k) for k in perm if str(pl[int(k)][1]).upper() != "IND"]
        return non_ind[:max_pilot_tiles][shard::n_shards]
    if mode == "locked_ind":
        n_shards = shards or LOCKED_IND_SHARDS
        if not (0 <= shard < n_shards):
            raise ValueError(f"locked_ind shard must be in [0, {n_shards - 1}], got {shard}")
        ind_all = [int(k) for k in range(len(pl)) if str(pl[int(k)][1]).upper() == "IND"]
        return ind_all[shard::n_shards]
    raise ValueError(f"Unsupported mode: {mode!r} (expected 'pilot' or 'locked_ind')")


def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _append_csv_row(path: str, fieldnames: Sequence[str], row: dict[str, Any]) -> None:
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _sync_resume_artifacts(
    raw_dir: str,
    state_path: str,
    resume_dirs: Sequence[str],
) -> tuple[dict[str, Any], set[str]]:
    """Collect previously saved `w_*.npz` and checkpoint state without duplicating work."""
    state: dict[str, Any] = {
        "completed_places": [],
        "permanent_skips": [],
        "completed_tiles": [],
        "transient_failures": [],
        "runs": 0,
    }
    search_dirs = [os.path.dirname(state_path)] + [os.path.abspath(d) for d in resume_dirs if d]
    for root in search_dirs:
        if not os.path.isdir(root):
            continue
        for cand_state in glob.glob(os.path.join(root, "**", os.path.basename(state_path)), recursive=True):
            try:
                prev = json.loads(open(cand_state, encoding="utf-8").read())
                for key in ("completed_places", "permanent_skips", "completed_tiles"):
                    merged = set(state[key]) | set(prev.get(key, []))
                    state[key] = sorted(merged)
                state["runs"] = max(int(state["runs"]), int(prev.get("runs", 0)))
            except Exception:
                pass
        for rf in glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True):
            dst = os.path.join(raw_dir, os.path.basename(rf))
            if not os.path.exists(dst):
                try:
                    shutil.copy2(rf, dst)
                except OSError:
                    pass

    done_tiles: set[str] = set(str(t) for t in state["completed_tiles"])
    for rf in glob.glob(os.path.join(raw_dir, "w_*.npz")):
        name = os.path.basename(rf)
        if name.startswith("w_") and name.endswith(".npz") and os.path.getsize(rf) > 0:
            done_tiles.add(name[2:-4])
    state["completed_tiles"] = sorted(done_tiles)
    return state, done_tiles


def run_shard_extraction(
    *,
    mode: str,
    shard: int,
    shards: int | None = None,
    pl: Sequence[tuple],
    th: Any,
    world_tile_fn: Callable[[tuple], tuple[int, Any]],
    out_root: str,
    n_scenes: int = 60,
    max_hours: float = DEFAULT_MAX_HOURS,
    max_workers: int = 1,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    max_pilot_tiles: int = MAX_PILOT_TILES,
    resume_dirs: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one serial-safe shard with per-tile checkpoint save, resume, and failure logs."""
    os.makedirs(out_root, exist_ok=True)
    raw_dir = os.path.join(out_root, "world_tiles")
    os.makedirs(raw_dir, exist_ok=True)

    shard_indices = get_shard_place_indices(pl, mode=mode, shard=shard, shards=shards, max_pilot_tiles=max_pilot_tiles)
    state_path = os.path.join(out_root, f"shard_state_{shard}.json")
    tiles_csv = os.path.join(out_root, f"shard_tiles_{shard}.csv")
    failures_csv = os.path.join(out_root, f"shard_failures_{shard}.csv")

    state, done_tiles = _sync_resume_artifacts(raw_dir, state_path, resume_dirs)
    state["runs"] = int(state.get("runs", 0)) + 1
    state["mode"] = mode
    state["shard"] = int(shard)
    state["target_place_indices"] = list(shard_indices)

    skip_places = set(int(x) for x in state["completed_places"]) | set(int(x) for x in state["permanent_skips"])
    pending_indices = [idx for idx in shard_indices if idx not in skip_places]
    skipped_on_resume = len(shard_indices) - len(pending_indices)
    _atomic_write_json(state_path, state)

    tile_fields = [
        "timestamp",
        "place_idx",
        "kind",
        "country",
        "lat",
        "lon",
        "status",
        "tile",
        "scenes",
        "errors",
        "w_npz_mb",
        "elapsed_sec",
    ]
    fail_fields = [
        "timestamp",
        "place_idx",
        "kind",
        "country",
        "lat",
        "lon",
        "status",
        "reason",
        "elapsed_sec",
    ]

    t0 = time.time()
    stop_ts = t0 + max_hours * 3600.0
    n_success_run = 0
    n_failed_run = 0
    paused_for_budget = False

    def _record_result(place_idx: int, res: Any, dt_sec: float) -> None:
        nonlocal n_success_run, n_failed_run
        kind, ctry, lat0, lon0 = pl[place_idx]
        ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        if isinstance(res, dict):
            tile = str(res["tile"])
            w_path = os.path.join(raw_dir, f"w_{tile}.npz")
            w_mb = round(os.path.getsize(w_path) / (1024 * 1024), 2) if os.path.isfile(w_path) else 0.0
            done_tiles.add(tile)
            if place_idx not in state["completed_places"]:
                state["completed_places"].append(place_idx)
            state["completed_tiles"] = sorted(done_tiles)
            n_success_run += 1
            _append_csv_row(
                tiles_csv,
                tile_fields,
                dict(
                    timestamp=ts,
                    place_idx=place_idx,
                    kind=kind,
                    country=ctry,
                    lat=round(float(lat0), 4),
                    lon=round(float(lon0), 4),
                    status="ok",
                    tile=tile,
                    scenes=res.get("scenes", 0),
                    errors=res.get("errors", 0),
                    w_npz_mb=w_mb,
                    elapsed_sec=round(dt_sec, 2),
                ),
            )
            if int(res.get("errors", 0)) > 0:
                _append_csv_row(
                    failures_csv,
                    fail_fields,
                    dict(
                        timestamp=ts,
                        place_idx=place_idx,
                        kind=kind,
                        country=ctry,
                        lat=round(float(lat0), 4),
                        lon=round(float(lon0), 4),
                        status="partial_scene_errors",
                        reason=json.dumps(res.get("first_error", [])),
                        elapsed_sec=round(dt_sec, 2),
                    ),
                )
        else:
            reason = str(res)
            is_perm = reason.startswith(PERMANENT_SKIP_PREFIXES)
            is_timeout = "time limit" in reason.lower()
            status = "permanent_skip" if is_perm else ("time_limit" if is_timeout else "failed")
            if is_perm and place_idx not in state["permanent_skips"]:
                state["permanent_skips"].append(place_idx)
            elif not is_perm:
                state["transient_failures"].append({"place_idx": place_idx, "reason": reason[:200], "timestamp": ts})
            n_failed_run += 1
            _append_csv_row(
                tiles_csv,
                tile_fields,
                dict(
                    timestamp=ts,
                    place_idx=place_idx,
                    kind=kind,
                    country=ctry,
                    lat=round(float(lat0), 4),
                    lon=round(float(lon0), 4),
                    status=status,
                    tile="",
                    scenes=0,
                    errors=1,
                    w_npz_mb=0.0,
                    elapsed_sec=round(dt_sec, 2),
                ),
            )
            _append_csv_row(
                failures_csv,
                fail_fields,
                dict(
                    timestamp=ts,
                    place_idx=place_idx,
                    kind=kind,
                    country=ctry,
                    lat=round(float(lat0), 4),
                    lon=round(float(lon0), 4),
                    status=status,
                    reason=reason[:300],
                    elapsed_sec=round(dt_sec, 2),
                ),
            )
        state["last_updated_utc"] = ts
        state["elapsed_sec"] = round(time.time() - t0, 2)
        _atomic_write_json(state_path, state)

    if max_workers <= 1:
        for pos, n in enumerate(pending_indices, 1):
            if time.time() >= stop_ts:
                paused_for_budget = True
                _record_result(n, "time limit before launch", 0.0)
                break
            t_tile0 = time.time()
            try:
                _, res = world_tile_fn((n, *pl[n], n_scenes, raw_dir, th, stop_ts, frozenset(done_tiles)))
            except Exception as exc:
                res = f"exception: {exc!r}"
            _record_result(n, res, time.time() - t_tile0)
            print(
                f"[{mode} shard {shard}] ({pos}/{len(pending_indices)}) place={n} {pl[n][:2]} -> {str(res)[:160]}",
                flush=True,
            )
            if isinstance(res, str) and "time limit" in res.lower():
                paused_for_budget = True
                break
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(world_tile_fn, (n, *pl[n], n_scenes, raw_dir, th, stop_ts, frozenset(done_tiles))): (n, time.time())
                for n in pending_indices
            }
            for fut in as_completed(futs):
                n, t_tile0 = futs[fut]
                try:
                    _, res = fut.result()
                except Exception as exc:
                    res = f"exception: {exc!r}"
                _record_result(n, res, time.time() - t_tile0)

    state["paused_for_budget"] = paused_for_budget
    _atomic_write_json(state_path, state)

    excl = ("IND",) if mode == "pilot" else ()
    fixed_plume = FIXED_PLUME_PILOT_TILES if mode == "pilot" else FIXED_PLUME_LOCKED_IND_TILES
    manifest = build_cache_bundle(
        tile_dir=raw_dir,
        out_dir=out_root,
        exclude_countries=excl,
        min_valid_frac=min_valid_frac,
        allowed_plume_tiles=fixed_plume,
        enforce_fixed_plume_list=True,
    )
    manifest["mode"] = mode
    manifest["shard"] = int(shard)
    manifest["target_tiles_in_shard"] = len(shard_indices)
    manifest["skipped_on_resume"] = int(skipped_on_resume)
    manifest["succeeded_this_run"] = int(n_success_run)
    manifest["failed_this_run"] = int(n_failed_run)
    manifest["paused_for_budget"] = paused_for_budget
    manifest["max_workers"] = int(max_workers)
    manifest["extractor_runtime_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(out_root, "cache_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def estimate_shard_plan(
    pl: Sequence[tuple] | None = None,
    pilot_shards: int = PILOT_SHARDS,
    locked_ind_shards: int = LOCKED_IND_SHARDS,
) -> dict[str, Any]:
    """Compute exact 10-shard (6 pilot + 4 locked IND) tile counts, <9h serial bounds, and storage."""
    if pl is None:
        pilot_counts = [len(range(s, MAX_PILOT_TILES, pilot_shards)) for s in range(pilot_shards)]
        ind_counts = [len(range(s, 58, locked_ind_shards)) for s in range(locked_ind_shards)]
    else:
        pilot_counts = [len(get_shard_place_indices(pl, "pilot", s, pilot_shards)) for s in range(pilot_shards)]
        ind_counts = [len(get_shard_place_indices(pl, "locked_ind", s, locked_ind_shards)) for s in range(locked_ind_shards)]

    # Empirical timings from 2-tile Kaggle CPU test (16.40m mean, 18.85m max) + ~4-6m/tile buffer for exact full-res L1C decode
    min_per_tile_fast = 16.40
    min_per_tile_est = 22.00
    min_per_tile_worst = 26.00
    raw_mb_per_tile = 149.6
    subcell_mb_per_tile = 5.41 / 2.0
    plume_mb_per_tile = 295.51 / 2.0

    # Exact slot assignment modulo 6 for train-only pilot plume places ([7, 43, 99, 26, 5, 87, 3, 36] + [83, 8, 10, 11, 13, 21, 27, 28])
    pilot_slots = [7, 43, 99, 26, 5, 87, 3, 36, 83, 8, 10, 11, 13, 21, 27, 28]
    pilot_plume_counts = [sum(1 for sl in pilot_slots if sl % pilot_shards == s) for s in range(pilot_shards)]
    # Exact positions [0, 2, ...] of 44PLT, 43PHK, 44RLU, 44PKC within sorted IND indices
    ind_plume_counts = [sum(1 for p_i in range(4) if p_i % locked_ind_shards == s) for s in range(locked_ind_shards)]

    rows = []
    for s, cnt in enumerate(pilot_counts):
        p_cnt = pilot_plume_counts[s]
        rows.append(
            {
                "shard_name": f"pilot_{s}",
                "mode": "pilot",
                "shard_idx": s,
                "places": cnt,
                "serial_est_hours": round(cnt * min_per_tile_est / 60.0, 2),
                "serial_worst_hours": round(cnt * min_per_tile_worst / 60.0, 2),
                "fits_under_9h_serial": (cnt * min_per_tile_worst / 60.0) < 9.0,
                "raw_w_gb": round(cnt * raw_mb_per_tile / 1024.0, 2),
                "subcell_mb": round(cnt * subcell_mb_per_tile, 1),
                "fixed_plume_tiles": p_cnt,
                "plume_343m_gb": round(p_cnt * plume_mb_per_tile / 1024.0, 2),
            }
        )
    for s, cnt in enumerate(ind_counts):
        p_cnt = ind_plume_counts[s]
        rows.append(
            {
                "shard_name": f"locked_ind_{s}",
                "mode": "locked_ind",
                "shard_idx": s,
                "places": cnt,
                "serial_est_hours": round(cnt * min_per_tile_est / 60.0, 2),
                "serial_worst_hours": round(cnt * min_per_tile_worst / 60.0, 2),
                "fits_under_9h_serial": (cnt * min_per_tile_worst / 60.0) < 9.0,
                "raw_w_gb": round(cnt * raw_mb_per_tile / 1024.0, 2),
                "subcell_mb": round(cnt * subcell_mb_per_tile, 1),
                "fixed_plume_tiles": p_cnt,
                "plume_343m_gb": round(p_cnt * plume_mb_per_tile / 1024.0, 2),
            }
        )
    return {
        "n_shards_total": pilot_shards + locked_ind_shards,
        "pilot_shards": pilot_shards,
        "locked_ind_shards": locked_ind_shards,
        "shards": rows,
        "totals": {
            "total_places": sum(r["places"] for r in rows),
            "pilot_places": sum(pilot_counts),
            "locked_ind_places": sum(ind_counts),
            "total_raw_w_gb": round(sum(r["raw_w_gb"] for r in rows), 2),
            "total_subcell_mb": round(sum(r["subcell_mb"] for r in rows), 1),
            "fixed_plume_tiles": sum(r["fixed_plume_tiles"] for r in rows),
            "total_plume_343m_gb": round(sum(r["plume_343m_gb"] for r in rows), 2),
        },
    }


def estimate_6_shard_plan(pl: Sequence[tuple] | None = None) -> dict[str, Any]:
    """Backwards-compatible alias returning the current 10-shard (6+4) plan."""
    return estimate_shard_plan(pl)
