from hashlib import sha256

import pytest

from V3_EXPORT_PIPELINE.v90_ads import available_action, verified_handle


def test_recovery_pin_and_original_job():
    record = dict(job='registered-forecast-id', scope_sha256='original')
    previous = dict(job_id_sha256=sha256(record['job'].encode()).hexdigest(), v88_scope_sha256='original')
    assert verified_handle(record, 'original', previous)[0] == record['job']
    with pytest.raises(ValueError):
        verified_handle(dict(record, job='different-forecast-id'), 'original', previous)


def test_two_status_checks_and_no_body_replay():
    polls = [dict(purpose='saved job status')] * 2
    assert available_action(polls[:1], 2, 'running') == 'check'
    assert available_action(polls, 2, 'running') == 'stop'
    assert available_action(polls, 2, 'successful') == 'download'
    assert available_action(polls + [dict(purpose='original job body')], 2, 'successful') == 'stop'
