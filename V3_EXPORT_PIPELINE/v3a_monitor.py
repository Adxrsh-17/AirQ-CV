"""Observe tagged Earth Engine compute usage without estimating EECU from elapsed time."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
import re
import subprocess

from .contract import read_json, write_json, z
from .v3a import PROJECT, WORKLOAD


def observe(run, cloud_cli=False, *, workload=WORKLOAD):
    from google.auth.transport.requests import AuthorizedSession
    from ee.data import get_persistent_credentials
    executions=[read_json(p) for p in run.glob("execution_*.json")]
    if not executions:
        raise ValueError("No recorded execution interval for this project and workload tag")
    start=min(x["start_utc"] for x in executions)
    end=z(datetime.now(UTC))
    result=dict(project=PROJECT,workload_tag=workload,start_utc=start,observed_utc=end,metrics={},
                credential_source="existing_cloud_cli" if cloud_cli else "existing_earth_engine")
    try:
        if cloud_cli:
            from google.oauth2.credentials import Credentials
            proc=subprocess.run(["pwsh","-NoProfile","-Command","gcloud auth print-access-token --quiet"],
                                capture_output=True,text=True,timeout=25)
            if proc.returncode or len(proc.stdout.splitlines())!=1:
                raise ValueError("Existing Cloud CLI session could not supply a monitoring token")
            creds=Credentials(token=proc.stdout.strip(),quota_project_id=PROJECT)
        else:
            creds=get_persistent_credentials()
        if hasattr(creds,"with_quota_project"):
            creds=creds.with_quota_project(PROJECT)
        with AuthorizedSession(creds) as http:
            for suffix in ("usage_time","in_progress_usage_time"):
                key=f"earthengine.googleapis.com/project/cpu/{suffix}"
                url=f"https://monitoring.googleapis.com/v3/projects/{PROJECT}/timeSeries"
                opts={"filter":f'metric.type="{key}" AND metric.labels.workload_tag="{workload}"',
                      "interval.startTime":start,"interval.endTime":end,"view":"FULL","pageSize":100000}
                points=[]
                for _ in range(10):
                    response=http.get(url,params=opts,timeout=(10,30))
                    if not response.ok:
                        error=response.json().get("error",{})
                        result["metrics"][suffix]=dict(status="INCONCLUSIVE",http_status=response.status_code,
                            detail=error.get("status",""),
                            reasons=[x.get("reason") for x in error.get("details",[]) if x.get("reason")])
                        break
                    body=response.json()
                    for series in body.get("timeSeries",[]):
                        if series.get("metricKind")!="DELTA":
                            raise ValueError("The monitoring metric is not a measured delta series")
                        for observation in series["points"]:
                            value=observation["value"]
                            points.append(dict(interval=observation["interval"],value=float(value.get("doubleValue",value.get("int64Value"))),
                                               labels=series["metric"].get("labels",{})))
                    if not body.get("nextPageToken"):
                        result["metrics"][suffix]=dict(status="MEASURED" if points else "INCONCLUSIVE",
                                                       points=points,eecu_seconds=sum(x["value"] for x in points) if points else None)
                        break
                    opts["pageToken"]=body["nextPageToken"]
                else:
                    result["metrics"][suffix]=dict(status="INCONCLUSIVE",detail="Page cap; sum withheld")
    except Exception as exc:
        result["status"]="INCONCLUSIVE"
        result["error"]=re.sub(r"https?://\S+","[url]",str(exc))[:200]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cloud-cli",action="store_true")
    p.add_argument("--workload",default=WORKLOAD)
    args=p.parse_args()
    write_json(args.out,observe(args.run,args.cloud_cli,workload=args.workload))
