"""Check and register V9.5 without rescoring or reading protected targets."""

from datetime import datetime
import json

from .contract import ROOT, digest
from .v6_uk_verify import ancestors
from .v70_prospective import confirmation
from .v71_review import verify_zip
from .v76_ads import atomically, sealed_scope
from .v84_verify import REGISTRY
from .v90_ads import load
from .v91_kernel import OUT as V91
from .v93_forecast import OUT as V93
from .v94_delivery import PROPOSAL
from .v94_verify import OUT as V94, PHASE as PHASE94
from .v95_portable import ARCHIVE, OUT, PORTABLE
from .v95_receipts import Plan

PHASE = "v9_5_external_data_readiness_and_development_closure"


def check():
    registry = load(REGISTRY)
    prior = registry[PHASE94]
    manifest = V94 / "V94_ARTIFACT_MANIFEST.json"
    if digest(manifest) != prior["manifest_sha256"] or load(manifest) != prior["artifacts_sha256"]:
        raise ValueError("Previous manifest differs")
    for relative, expected in prior["artifacts_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("V9.4 predecessor differs: " + relative)
    old_archive = ROOT / ARCHIVE
    portable = load(OUT / "V95_PORTABLE_VERIFICATION.json")
    old_members = verify_zip(old_archive)
    fixed_members = verify_zip(PORTABLE)
    if (digest(old_archive) != portable["original_sha256"] or digest(PORTABLE) != portable["portable_sha256"]
            or old_members.keys() != fixed_members.keys()
            or [m for m in old_members if old_members[m] != fixed_members[m]] != ["README.md"]):
        raise ValueError("Original or portable archive differs")
    template = load(OUT / "V95_PILOT_CONFIG_TEMPLATE.json")
    _, original_pin = sealed_scope(V93 / "V93_DIRECT_DELIVERY_PROPOSAL.json")
    proposed, triage_pin = sealed_scope(PROPOSAL)
    if (template["original_proposal_sha256"], template["v94_triage_proposal_sha256"]) != (original_pin, triage_pin):
        raise ValueError("Direct-feed proposal hashes differ")
    begin, end = [datetime.fromisoformat(template["provisional_" + k + "_utc"]) for k in ("start", "stop_exclusive")]
    if ((begin, end) != tuple(datetime.fromisoformat(proposed["triage"][k]) for k in ("conditional_start_utc", "conditional_end_utc"))
            or template["state"] != "TEMPLATE_UNAUTHORIZED_UNSCHEDULED"
            or any(template[k] for k in ("effective_start_utc", "approved_https_endpoint", "custodian_written_approval_reference_and_sha256"))):
        raise ValueError("An inactive pilot boundary differs")
    budget = Plan(begin, end, ("PM25_a", "PM25_b")).budget()
    if budget["maximum_gets"] != template["budget"]["maximum_gets"] or budget["minimum_complete_probes"] != 274:
        raise ValueError("Pilot arithmetic differs")
    collector = load(OUT / "V95_COLLECTOR_READONLY.json")
    if any(collector[k] for k in ("additional_live_requests", "scheduler_changes", "value_hash_mismatches")):
        raise ValueError("Registered collector boundaries differ")
    _, chennai = sealed_scope(V91 / "V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json")
    plan, _, february = confirmation()
    return {
        **ancestors(),
        "v94_artifact_hashes_verified": len(prior["artifacts_sha256"]),
        "archive_members_verified_each": len(fixed_members),
        "original_archive_sha256": portable["original_sha256"],
        "portable_archive_sha256": portable["portable_sha256"],
        "first_proposal_sha256": original_pin, "fallback_proposal_sha256": triage_pin,
        "deferred_chennai_sha256": chennai, "february_protocol_sha256": february,
        "february_bundle_sha256": plan["bundle_sha256"], "pilot_arithmetic": budget,
        "fits": 0, "scores": 0, "extra_openaq_gets": 0, "pilot_gets": 0,
        "protected_target_reads": 0, "communications_dispatched": 0,
    }


def register(proof):
    atomically(OUT / "V95_VERIFICATION.json", proof)
    manifest = OUT / "V95_ARTIFACT_MANIFEST.json"
    members = [p for p in OUT.rglob("*") if p.is_file() and p != manifest]
    members.extend((ROOT / "V3_EXPORT_PIPELINE").glob("v95_*.py"))
    members.extend((ROOT / "V3_EXPORT_PIPELINE/tests").glob("test_v95_*.py"))
    members.append(PORTABLE)
    entries = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(members)}
    atomically(manifest, entries)
    registry = load(REGISTRY)
    record = {
        "status": "DEVELOPMENT_CLOSED_PENDING_EXTERNAL_PROVENANCE",
        "directory": OUT.relative_to(ROOT).as_posix(),
        "artifacts_sha256": entries,
        "manifest_sha256": digest(manifest),
    }
    if PHASE in registry and registry[PHASE] != record:
        raise ValueError("An existing V9.5 registry entry differs")
    if PHASE not in registry:
        registry[PHASE] = record
        atomically(REGISTRY, registry)
    return len(entries)


if __name__ == "__main__":
    import sys
    verified = check()
    print(json.dumps(verified | ({"sealed_artifacts": register(verified)} if "--register" in sys.argv else {}), indent=2))
