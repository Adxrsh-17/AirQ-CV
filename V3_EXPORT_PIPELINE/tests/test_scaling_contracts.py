import numpy as np
import pytest
import sqlite3

from airq_s2_earthsearch.native import FIELDS
from airq_s2_earthsearch.pipeline import OUTPUT_NAMES
from V3_EXPORT_PIPELINE.contract import ROOT, read_json
from V3_EXPORT_PIPELINE.execution_manifest import freeze_inventory, optical_slots, windows


def test_feature_schema_reconciles_native_and_legacy_by_explicit_index():
    schema = read_json(ROOT/"V3_FEATURE_SCHEMA.json")
    legacy = schema["legacy_earthsearch_reference"]
    assert tuple(legacy["order"]) == OUTPUT_NAMES
    assert tuple(legacy["order"][i] for i in legacy["canonical_zero_based_positions"]) == FIELDS
    assert tuple(row["name"] for row in schema["fields"]) == FIELDS
    assert schema["support"]["mask_shape"] == [len(FIELDS),schema["grid"]["height"],schema["grid"]["width"]]


def test_schedule_excludes_partial_tail_and_preserves_edge_rectangles():
    cfg = dict(historical_start_utc="2020-01-01",historical_end_exclusive_utc="2020-01-12",cadence_days=5)
    assert [(a.day,b.day) for a,b in windows(cfg)] == [(1,6),(6,11)]
    domain = np.array([[1,1,0],[1,0,1],[1,1,0]],bool)
    assert list(optical_slots(domain,2)) == [(0,0,2,2),(0,2,2,1),(2,0,1,2)]


def test_frozen_inventory_is_idempotent_and_refuses_version_replacement(tmp_path):
    ledger=tmp_path/"tasks.db"
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE tasks(task_id TEXT,kind TEXT,state TEXT,source_inventory_sha256 TEXT)")
        db.execute("INSERT INTO tasks VALUES ('t','s2_tile','PENDING_AUTHORIZATION',NULL)")
    inventory=tmp_path/"items.json"
    inventory.write_text('{"features":[{"id":"selected"}]}')
    freeze_inventory(ledger,"t",inventory)
    freeze_inventory(ledger,"t",inventory)
    inventory.write_text('{"features":[{"id":"changed"}]}')
    with pytest.raises(ValueError,match="different frozen source"):
        freeze_inventory(ledger,"t",inventory)
