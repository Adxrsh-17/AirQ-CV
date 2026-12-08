"""Plan and resume reconstruction bookkeeping locally, without submitting remote jobs."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sqlite3

import numpy as np

from .contract import ROOT, digest, load_boundary, read_json, target_grid, utc
from .verify import verify_product


def windows(config):
    start = utc(config["historical_start_utc"]+"T00:00:00Z")
    limit = utc(config["historical_end_exclusive_utc"]+"T00:00:00Z")
    step = timedelta(days=config["cadence_days"])
    if step <= timedelta(0) or limit <= start:
        raise ValueError("Invalid sealed window range")
    while start+step <= limit:
        yield start,start+step
        start += step


def optical_slots(domain, size):
    h,w = domain.shape
    for r in range(0,h,size):
        for c in range(0,w,size):
            th,tw = min(size,h-r),min(size,w-c)
            if domain[r:r+th,c:c+tw].any():
                yield r,c,th,tw


def verify_retained(pilot, plan, cfg, grid, domain):
    retained = {}
    for row in plan["planned"]:
        directory = pilot/row["directory"]
        if row["kind"] == "s2" or not (directory/"record.json").exists():
            continue
        verification = verify_product(pilot,row,cfg,grid,domain)
        day = row["issue"][:10] if row["kind"]=="weather" else row["start"][:10]
        product = "ERA5" if row["kind"] == "weather" else row["product"]
        name = f"{row['kind']}:{product}:{day}"
        retained[name] = (str((directory/"record.json").resolve()),verification["arrays_sha256"])
    return retained


def bootstrap(pilot, path, tile_size):
    if not 1 <= tile_size <= 10:
        raise ValueError("Invalid optical tile size")
    source = pilot/"source_snapshot"
    cfg = read_json(source/"pilot.json")
    plan = read_json(pilot/"plan.json")
    schema = ROOT/"V3_FEATURE_SCHEMA.json"
    if plan["final_access"] or any(digest(source/name)!=h for name,h in plan["source_sha256"].items()):
        raise ValueError("Pilot scope or recipe seal failed")
    grid,domain = target_grid(cfg,load_boundary(source/"tamil_nadu.geojson"))
    if (plan["grid"]!=grid.metadata() or read_json(schema)["grid"]!=grid.metadata() or
            digest(pilot/"domain.npy")!=plan["domain_sha256"] or
            not np.array_equal(domain,np.load(pilot/"domain.npy",allow_pickle=False))):
        raise ValueError("Sealed grid or domain differs from manifest inputs")
    retained = verify_retained(pilot,plan,cfg,grid,domain)
    envelope = dict(version=plan["version"],pilot_plan_sha256=digest(pilot/"plan.json"),
                    feature_schema_sha256=digest(schema),tile_size=tile_size,grid=grid.metadata(),
                    full_export_authorized=False,final_access=False,attempt_limit=3)
    settings = json.dumps(envelope,sort_keys=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(path,timeout=30) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS manifest (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY, kind TEXT NOT NULL, product TEXT NOT NULL,
                issue TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
                row INTEGER, col INTEGER, height INTEGER, width INTEGER,
                state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                source_inventory_sha256 TEXT, receipt TEXT, arrays_sha256 TEXT
            );
            CREATE INDEX IF NOT EXISTS task_lookup ON tasks(state,kind,issue);
        """)
        earlier = db.execute("SELECT value FROM manifest WHERE name='settings'").fetchone()
        if earlier and earlier[0]!=settings:
            raise ValueError("Existing manifest belongs to another sealed recipe or tile schedule")
        db.execute("INSERT OR IGNORE INTO manifest VALUES ('settings',?)",(settings,))
        slots = list(optical_slots(domain,tile_size))
        def tasks():
            for start,end in windows(cfg):
                issue = start
                day = issue.date().isoformat()
                def task(kind,product,lo,hi,slot=(None,)*4):
                    key = f"{kind}:{product}:{day}"
                    if slot[0] is not None:
                        key += f":r{slot[0]}c{slot[1]}"
                    status = "RETAINED_VERIFIED" if key in retained else "PENDING_AUTHORIZATION"
                    receipt,hash_value = retained.get(key,(None,None))
                    return (key,kind,product,issue.isoformat(),lo.isoformat(),hi.isoformat(),*slot,status,receipt,hash_value)
                for gas in cfg["s5p"]:
                    yield task("s5p",gas,start,end)
                weather_end=issue-timedelta(days=cfg["weather"]["latency_assumption_days"])
                yield task("weather","ERA5",weather_end-timedelta(days=1),weather_end)
                opt_end=issue-timedelta(days=cfg["s2"]["latency_assumption_days"])
                opt_start=opt_end-timedelta(days=cfg["s2"]["lookback_days"])
                yield task("s2_mosaic","s2",opt_start,opt_end)
                for slot in slots:
                    yield task("s2_tile","s2",opt_start,opt_end,slot)
        db.executemany("""INSERT OR IGNORE INTO tasks (task_id,kind,product,issue,start,end,row,col,height,width,
                       state,receipt,arrays_sha256) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",tasks())
        observed={k:(r,s) for k,r,s in db.execute("SELECT task_id,receipt,arrays_sha256 FROM tasks WHERE state='RETAINED_VERIFIED'")}
        if observed!=retained:
            raise ValueError("Ledger's retained rows differ from verified inputs")
    return summarize(path)


def summarize(path):
    with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro",uri=True) as db:
        settings=json.loads(db.execute("SELECT value FROM manifest WHERE name='settings'").fetchone()[0])
        counts=[dict(kind=k,state=s,count=n) for k,s,n in db.execute(
            "SELECT kind,state,count(*) FROM tasks GROUP BY kind,state ORDER BY kind,state")]
        return dict(settings=settings,task_counts=counts)


def freeze_inventory(path, task_id, inventory):
    """Bind a complete reviewed tile inventory before any checkpoint can be published."""
    if not isinstance(read_json(inventory).get("features"),list):
        raise ValueError("Expected frozen optical STAC features")
    identity=digest(inventory)
    with sqlite3.connect(path,timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        row=db.execute("SELECT kind,state,source_inventory_sha256 FROM tasks WHERE task_id=?",(task_id,)).fetchone()
        if row is None or row[0]!="s2_tile" or row[1] not in ("PENDING_AUTHORIZATION","COMPLETED_VERIFIED"):
            raise ValueError("Inventory requires a planned optical tile")
        if row[2] not in (None,identity):
            raise ValueError("Optical tile already has a different frozen source inventory")
        if row[2] is None:
            db.execute("UPDATE tasks SET source_inventory_sha256=? WHERE task_id=?",(identity,task_id))


def checkpoint_tile(path, pilot, tile, task_id, inventory_sha256):
    """Record a complete independently validated local tile; never launch a job."""
    from .s2_native_validate import validate_tile

    record=read_json(tile/"record.json")
    validation=validate_tile(pilot,tile)
    if not validation["ok"] or inventory_sha256!=record["items_sha256"] or record["cohort"]:
        raise ValueError("Checkpoint needs the full frozen source inventory")
    r,c=record["parent_offset"]
    expected=("s2_tile",utc(record["issue"]).isoformat(),utc(record["start"]).isoformat(),
              utc(record["end"]).isoformat(),r,c,record["grid"]["height"],record["grid"]["width"])
    with sqlite3.connect(f"{path}",timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        spec=json.loads(db.execute("SELECT value FROM manifest WHERE name='settings'").fetchone()[0])
        if spec["pilot_plan_sha256"]!=digest(pilot/"plan.json") or record.get("feature_schema_sha256")!=spec["feature_schema_sha256"]:
            raise ValueError("Checkpoint grid recipe or feature schema is outside this manifest")
        row=db.execute("SELECT kind,issue,start,end,row,col,height,width,state,source_inventory_sha256,arrays_sha256 "
                       "FROM tasks WHERE task_id=?",(task_id,)).fetchone()
        if row is None or row[:8]!=expected:
            raise ValueError("Checkpoint does not own the planned tile slot or time interval")
        if row[8]=="COMPLETED_VERIFIED":
            if row[9:]!=(inventory_sha256,record["arrays_sha256"]):
                raise ValueError("Existing completed checkpoint has different bytes or source inventory")
            return
        if row[8]!="PENDING_AUTHORIZATION" or row[9]!=inventory_sha256:
            raise ValueError("Unexpected prior task state or different frozen source inventory")
        db.execute("UPDATE tasks SET state='COMPLETED_VERIFIED',source_inventory_sha256=?,receipt=?,arrays_sha256=?,"
                   "attempts=attempts+1 WHERE task_id=?",
                   (inventory_sha256,str((tile/"record.json").resolve()),record["arrays_sha256"],task_id))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--pilot",type=Path,help="Create or reconcile same-plan tasks when supplied")
    p.add_argument("--tile-size",type=int,default=5)
    p.add_argument("--record-tile",type=Path,help="Optional already validated local tile to record")
    p.add_argument("--bind-inventory",type=Path,help="Bind a reviewed complete STAC snapshot to its planned tile")
    p.add_argument("--task-id")
    p.add_argument("--inventory-sha256")
    args=p.parse_args()
    if args.bind_inventory:
        if not (args.task_id and args.manifest.is_file()) or args.record_tile:
            p.error("--bind-inventory requires an existing manifest and --task-id")
        freeze_inventory(args.manifest,args.task_id,args.bind_inventory)
        result=summarize(args.manifest)
    elif args.record_tile:
        if not (args.pilot and args.task_id and args.inventory_sha256 and args.manifest.is_file()):
            p.error("--record-tile requires an existing manifest, --pilot, --task-id and --inventory-sha256")
        checkpoint_tile(args.manifest,args.pilot,args.record_tile,args.task_id,args.inventory_sha256)
        result=summarize(args.manifest)
    else:
        result=bootstrap(args.pilot,args.manifest,args.tile_size) if args.pilot else summarize(args.manifest)
    print(json.dumps(result,indent=2))
