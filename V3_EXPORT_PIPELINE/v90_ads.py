"""Recover the sealed V8.8 ADS job without modifying predecessor receipts."""

from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic, sleep

from .contract import ROOT
from .v76_ads import API, ads_session, asset_href, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, retain
from .v84_acquire import READY, TERMINAL, call
from .v89_ads import OUT as V89, load, verify_job
from .v88_scope import SCOPE, private as original_cache

OUT = ROOT / 'experiments/AIRQ_ASTRA_V9_0_PREDICTIVE_EVIDENCE_20261207'
SCOPE90 = OUT / 'V90_ADS_RECOVERY_SCOPE.json'
RECEIPT = OUT / 'V90_ADS_PROFILE_RECEIPT.json'


def private():
    path = Path(os.environ['LOCALAPPDATA']) / 'AirQAstra/V9-0-Private'
    path.mkdir(exist_ok=True, parents=True)
    if path.resolve() != path or path.is_relative_to(ROOT) or 'onedrive' in str(path).casefold():
        raise ValueError('An unsynced local cache is required')
    return path


def verified_handle(record, pin, previous):
    ident = verify_job(record, pin, 'job')
    digest = sha256(ident.encode()).hexdigest()
    if previous['job_id_sha256'] != digest or previous['v88_scope_sha256'] != pin:
        raise ValueError('Original ADS job differs from the last verified checks')
    return ident, digest


def available_action(previous, limit, state):
    purposes = [r['purpose'] for r in previous]
    if state in READY and 'original job body' not in purposes:
        return 'download'
    if state in TERMINAL or state in READY or purposes.count('saved job status') >= limit:
        return 'stop'
    return 'check'


def run():
    config, pin = sealed_scope(SCOPE90)
    _, original_pin = sealed_scope(SCOPE)
    ident, ident_hash = verified_handle(load(original_cache() / 'ads_profile.json'), original_pin,
                                      load(V89 / 'V89_ADS_FINAL_PROFILE_RECEIPT.json'))
    state = (load(RECEIPT) if RECEIPT.exists() else dict(
        status='PENDING', scope_sha256=pin, original_scope_sha256=original_pin,
        job_id_sha256=ident_hash, provider_state=None))
    if (state['scope_sha256'], state['original_scope_sha256'], state['job_id_sha256']) != (pin, original_pin, ident_hash):
        raise ValueError('Recovery receipt differs from sealed job')
    if state['status'] == 'DOWNLOADED':
        checked_asset(private(), state)
        return state
    budget = Budget(private() / 'ads_recovery.sqlite3', config, pin)
    history = budget.records()
    elapsed = (datetime.now(UTC) - datetime.fromisoformat(history[0]['start'])).total_seconds() if history else 0
    deadline = monotonic() + max(0, config['max_wall_seconds'] - elapsed)
    url = API + '/retrieve/v1/jobs/' + ident
    try:
        action = available_action(history, config['max_status_checks'], state['provider_state'])
        if action == 'stop' or monotonic() + 52 >= deadline or state['status'] == 'TERMINAL':
            return state
        session, auth = ads_session()
        with session:
            if action == 'check':
                for _ in range(config['max_status_checks'] - len(history)):
                    m, body = call(session, config, budget, 'profile', 'saved job status', url, 350_000, deadline, auth)
                    state.update(provider_state=json.loads(body).get('status'), http=m['code'], checked_utc=m['received_utc'])
                    if state['provider_state'] in TERMINAL or m['code'] != 200:
                        state.update(status='TERMINAL')
                    atomically(RECEIPT, state)
                    if state['status'] == 'TERMINAL' or state['provider_state'] in READY:
                        break
                    if available_action(budget.records(), config['max_status_checks'], state['provider_state']) != 'check':
                        break
                    if monotonic() + config['min_interval_seconds'] + 52 >= deadline:
                        break
                    sleep(config['min_interval_seconds'])
            if state['provider_state'] in READY and state['status'] != 'TERMINAL':
                m, body = call(session, config, budget, 'profile', 'original result manifest', url + '/results',
                               350_000, deadline, auth)
                if m['code'] != 200:
                    raise ValueError('Original result manifest unavailable')
                m, body = call(session, config, budget, 'profile', 'original job body', asset_href(json.loads(body)),
                               config['profile_transfer_cap'], deadline)
                if m['code'] != 200 or not body.startswith((b'GRIB', b'PK')):
                    raise ValueError('Original profile result identity could not be verified')
                state.update(retain(body, private() / 'cams_profile.grib', m), status='DOWNLOADED')
    except (ValueError, KeyError, OSError) as exc:
        state.update(failure=type(exc).__name__)
    finally:
        atomically(RECEIPT, state)
        atomically(OUT / 'V90_ADS_RECOVERY_LEDGER.json', budget.records())
    return state


if __name__ == '__main__':
    print(run())
