from V3_EXPORT_PIPELINE.contract import utc
from V3_EXPORT_PIPELINE.v3c_source_screen import old_object
from V3_EXPORT_PIPELINE.v3c_dynamic import selected_headers


def test_archive_vintage_needs_identity_and_time():
    issue=utc("2023-07-20T00:00:00Z")
    receipt=dict(status=200,etag='"identity"',modified="Wed, 19 Jul 2023 14:00:00 GMT")
    assert old_object(receipt,issue)
    assert not old_object({**receipt,"etag":None},issue)
    assert not old_object({**receipt,"status":404},issue)
    assert not old_object({**receipt,"modified":"Tue, 25 Jul 2023 14:00:00 GMT"},issue)


def test_dynamic_plan_chooses_only_issue_available_alternate():
    issue=utc("2023-07-20T00:00:00Z")
    old=dict(status=200,etag='"a"',modified="Wed, 19 Jul 2023 14:00:00 GMT")
    proof={"attempts":{"SCL":[{**old,"status":404},old],"B4":old}}
    assert selected_headers(proof,issue)=={"SCL":old,"B4":old}
