"""Small explicit output guards for an immutable-raw audit."""

import csv
import json
from pathlib import Path


def protected_output(path, raw_root):
    destination, raw = Path(path).resolve(), Path(raw_root).resolve()
    if destination == raw or destination.is_relative_to(raw) or raw.is_relative_to(destination):
        raise ValueError(f"Output must be disjoint from raw data: {destination}")
    return destination


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list, tuple)) else v
                    for k, v in row.items()
                }
            )
