"""Command-line entry point for the isolated V3 pilot."""
import argparse
import json

from rasterio.features import bounds

from .contract import load_boundary, read_json, validate_config, write_json
from .pilot import attempt_path, execute, prepare
from .source_probe import query
from .verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","preflight","pilot","verify","catalog"))
    parser.add_argument("--run-id",required=True,help="New ID for an attempt, existing ID for verification")
    parser.add_argument("--project",help="Earth Engine-enabled Google Cloud project")
    parser.add_argument("--adc",action="store_true",help="Use Application Default Credentials explicitly")
    parser.add_argument("--reuse-gas-from",help="Previous run ID with compatible, verified gas outputs")
    args = parser.parse_args()
    if args.reuse_gas_from and args.stage != "pilot":
        parser.error("--reuse-gas-from requires the pilot stage")
    run = attempt_path(args.run_id)
    if args.stage=="plan":
        prepare(run)
        print(run/"plan.json")
        return 0
    if args.stage=="verify":
        summary=verify(run)
        print(json.dumps(summary,indent=2))
        # Level 3 cannot pass the full scientific QA-attribution gate.
        return 0 if summary["l3_transport_checks"]=="PASS" else 2
    if args.stage=="catalog":
        snapshot = run/"source_snapshot"
        config = read_json(snapshot/"pilot.json")
        start,end = validate_config(config)[-1]
        location = bounds(load_boundary(snapshot/"tamil_nadu.geojson"))
        report = query(start,end,location)
        write_json(run/"cdse_catalogue.json",report)
        print({gas:len(item["products"]) for gas,item in report["products"].items()})
        return 0
    if not args.project:
        parser.error("Earth Engine operations require --project")
    source = attempt_path(args.reuse_gas_from) if args.reuse_gas_from else None
    return execute(run,args.project,args.adc,args.stage=="preflight",reuse_source=source)


if __name__=="__main__":
    raise SystemExit(main())
