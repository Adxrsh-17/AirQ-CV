"""Builds worldwide collection kernels (local compile or Kaggle push):
python3 LandUse/scripts/make_world.py --mode pilot_dev|locked_ind|smoke|full --no-push"""
import argparse
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("legacy_mode", nargs="?", choices=["smoke", "pilot_dev", "locked_ind", "full"])
ap.add_argument("--mode", choices=["smoke", "pilot_dev", "locked_ind", "full"])
ap.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", "adarshpradeep17"))
ap.add_argument("--limit", type=int, default=100)
ap.add_argument("--nmax", type=int, default=60)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--exclude-countries", nargs="*", default=["IND"])
ap.add_argument("--with-modis", action="store_true")
ap.add_argument("--no-push", action="store_true")
ap.add_argument("--out-dir", default=None)
args = ap.parse_args()

mode = args.mode or args.legacy_mode or "pilot_dev"
base_dir = os.path.dirname(os.path.abspath(__file__))
a = open(os.path.join(base_dir, "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
b = open(os.path.join(base_dir, "world_extract.py"), encoding="utf-8").read()
base_out = args.out_dir or os.path.join(base_dir, "kaggle_world")

if mode == "smoke":
    shard_ids = [0]
elif mode == "locked_ind":
    ind_shards = 2 if args.shards == 4 else max(1, args.shards)
    shard_ids = list(range(ind_shards))
elif mode == "pilot_dev":
    shard_ids = list(range(max(1, args.shards)))
else:
    shard_ids = [0, 1, 2]

for s in shard_ids:
    d = os.path.join(base_out, f"{mode}_{s}" if mode in ("pilot_dev", "locked_ind") else (mode if mode != "full" else str(s)))
    os.makedirs(d, exist_ok=True)
    k = f"airq-world-{mode.replace('_', '-')}-{s}" if mode in ("pilot_dev", "locked_ind") else (f"airq-world-{mode.replace('_', '-')}" if mode != "full" else f"airq-world-{s}")
    excl = tuple(args.exclude_countries) if mode == "pilot_dev" else ()
    total_shards = len(shard_ids)
    header = (
        f"\nSHARD, SHARDS, LIMIT, NMAX_SCENES = {s}, {total_shards}, {10 if mode == 'smoke' else (args.limit if mode == 'pilot_dev' else None)}, {5 if mode == 'smoke' else args.nmax}\n"
        f"EXCLUDE_COUNTRIES = {excl!r}\n"
        f"USE_18_BANDS = True\n"
        f"WITH_MODIS = {bool(args.with_modis)!r}\n"
    )
    if mode == "smoke":
        body = b.replace("SHARD, 3, 10, 10.5", "SHARD, 3, 5, 10.5")
    elif mode == "pilot_dev":
        # Non-test pilot (~100 non-IND tiles): split deterministically across 4 shards (25 each), serial < 9h
        body = b.replace(
            "mine = [int(k) for k in o[shard::shards]] if not limit else [0, 2] + [int(k) for k in o[16:16 + limit]]",
            "pool = [int(k) for k in o if str(pl[int(k)][1]).upper() not in EXCLUDE_COUNTRIES]; pilot = pool[:limit] if limit else pool; mine = pilot[shard::shards]",
        ).replace("world_main(\"/kaggle/working\", SHARD, 3, 10, 10.5, LIMIT)", "world_main(\"/kaggle/working\", SHARD, SHARDS, NMAX_SCENES, 8.25, LIMIT)")
    elif mode == "locked_ind":
        # Locked India/TN evaluation dataset extracted strictly separately across 2 shards (29 places each)
        body = b.replace(
            "mine = [int(k) for k in o[shard::shards]] if not limit else [0, 2] + [int(k) for k in o[16:16 + limit]]",
            "ind_pool = [int(k) for k in range(len(pl)) if str(pl[int(k)][1]).upper() == 'IND']; mine = ind_pool[shard::shards]",
        ).replace("world_main(\"/kaggle/working\", SHARD, 3, 10, 10.5, LIMIT)", "world_main(\"/kaggle/working\", SHARD, SHARDS, NMAX_SCENES, 8.25, None)")
    else:
        body = b

    src = a + header + body
    compile(src, k, "exec")
    open(os.path.join(d, "world.py"), "w", encoding="utf-8").write(src)
    meta = dict(
        id=f"{args.owner}/{k}",
        title=k.replace("-", " ").replace("airq", "AirQ"),
        code_file="world.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=True,
        dataset_sources=[],
        competition_sources=[],
        kernel_sources=[],
        model_sources=[],
    )
    open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8").write(json.dumps(meta, indent=2))
    if not args.no_push:
        print(subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True).stdout.strip()[-160:])
