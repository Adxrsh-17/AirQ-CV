"""Builds and pushes worldwide collection kernels: python3 make_world.py --mode smoke|pilot|full"""
import argparse, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("legacy_mode", nargs="?", choices=["smoke", "pilot", "full"])
ap.add_argument("--mode", choices=["smoke", "pilot", "full"])
ap.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", "adarshpradeep17"))
ap.add_argument("--limit", type=int, default=100)
ap.add_argument("--exclude-countries", nargs="*", default=["IND"])
ap.add_argument("--no-push", action="store_true")
ap.add_argument("--out-dir", default=None)
args = ap.parse_args()

mode = args.mode or args.legacy_mode or "pilot"
base_dir = os.path.dirname(os.path.abspath(__file__))
a = open(os.path.join(base_dir, "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
b = open(os.path.join(base_dir, "world_extract.py"), encoding="utf-8").read()

base_out = args.out_dir or os.path.join(base_dir, "kaggle_world")
shards = [0] if mode in ("smoke", "pilot") else [0, 1, 2]
for s in shards:
    d = os.path.join(base_out, mode if mode != "full" else str(s))
    os.makedirs(d, exist_ok=True)
    k = f"airq-world-{mode}" if mode != "full" else f"airq-world-{s}"
    limit_val = 10 if mode == "smoke" else (args.limit if mode == "pilot" else None)
    excl = tuple(args.exclude_countries) if mode == "pilot" else ()
    src = a + f"\nSHARD, LIMIT, EXCLUDE_COUNTRIES = {s}, {limit_val}, {excl!r}\n"
    if mode == "smoke":
        src += b.replace("SHARD, 3, 10, 10.5", "SHARD, 3, 5, 10.5")
    elif mode == "pilot":
        # Non-test pilot: filter out locked countries (e.g. IND) before slicing `limit` tiles
        b_pilot = b.replace(
            "mine = [int(k) for k in o[shard::shards]] if not limit else [0, 2] + [int(k) for k in o[16:16 + limit]]",
            "pool = [int(k) for k in o if pl[int(k)][1] not in EXCLUDE_COUNTRIES]; mine = pool[:limit] if limit else pool[shard::shards]",
        ).replace("SHARD, 3, 10, 10.5", "SHARD, 1, 6, 10.0")
        src += b_pilot
    else:
        src += b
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
