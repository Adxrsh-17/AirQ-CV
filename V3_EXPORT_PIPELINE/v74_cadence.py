"""Measurement cadence diagnostics and a conservative provenance gate."""

from collections import Counter
from datetime import timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json
import os

from .contract import ROOT

OUT=ROOT/'experiments/AIRQ_ASTRA_V7_4_MEASUREMENT_INTEGRITY_20261204'
Q=timedelta(minutes=15)
PHASES=(0,15,30,45)
NATIVE_CADENCE_REJECTED='NATIVE_CADENCE_REJECTED_PHASE_LOCKED'
INSUFFICIENT='INSUFFICIENT_OR_QUARANTINED'
HOURLY='HOURLY_OR_COARSER'
VARIABLE='VARIABLE_UNVERIFIED_PROVENANCE'
RETROSPECTIVE='RETROSPECTIVE_NATIVE_QUALIFIED'
OPERATIONAL='OPERATIONAL_NATIVE_QUALIFIED'


def qualification_protocol():
    path=OUT/'V74_MEASUREMENT_QUALIFICATION_PROTOCOL.json'
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=path.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Cadence qualification seal differs')
    return json.loads(raw)


def private_dir():
    path=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V7-4-Private'
    if path.resolve()!=path or not path.is_dir() or 'onedrive' in str(path).casefold() or path.is_relative_to(ROOT):
        raise ValueError('Protected local output root unavailable')
    return path


class Series:
    """Keep a separate mask for conflicting duplicate timestamps."""

    def __init__(self):
        self.labels=set()
        self.values={}
        self.conflicts=set()
        self.states=Counter()

    def append(self, time, raw):
        self.labels.add(time)
        try:
            value=float(raw)
        except (ValueError,TypeError):
            value=None
        if value is None or not isfinite(value) or value in (-99999.,-9999.):
            self.states['missing_or_nonfinite']+=1
            return
        self.states['numeric']+=1
        if value<0:
            self.states['negative_numeric']+=1
        if time in self.conflicts:
            return
        previous=self.values.get(time)
        if previous is not None and previous!=value:
            self.states['conflicting_labels']+=1
            self.conflicts.add(time)
            self.values.pop(time)
        elif previous is not None:
            self.states['identical_duplicates']+=1
        else:
            self.values[time]=value


def phase_screen(values, config, interval_minutes=None):
    interval_minutes=interval_minutes or config['sampling_minutes']
    if type(interval_minutes) is not int or interval_minutes<=0 or 60%interval_minutes:
        raise ValueError('Set a source-supported whole-minute divisor of an hour')
    phases=tuple(range(0,60,interval_minutes))
    delta=timedelta(minutes=interval_minutes)
    group_size=60//interval_minutes
    complete=Counter()
    constant=Counter()
    linear=Counter()
    adjacent=Counter()
    adjacent_equal=Counter()
    for t,value in values.items():
        p=t.minute
        if p not in phases or t.second or t.microsecond:
            continue
        previous=values.get(t-delta)
        if previous is not None:
            adjacent[p]+=1
            adjacent_equal[p]+=previous==value
        group=[values.get(t+k*delta) for k in range(group_size)]
        if None in group:
            continue
        complete[p]+=1
        if len(set(group))==1:
            constant[p]+=1
        else:
            # Use tolerance only for recognising an arithmetic progression.
            step=(group[-1]-group[0])/(group_size-1)
            if group_size>=3 and all(abs(v-group[0]-k*step)<=1e-8 for k,v in enumerate(group)):
                linear[p]+=1
    by_phase={p:dict(n=complete[p],constant=constant[p],linear_nonconstant=linear[p],
                     adjacent=adjacent[p],adjacent_equal=adjacent_equal[p]) for p in phases}
    rate={p:constant[p]/complete[p] for p in phases if complete[p]>=config['minimum_complete_groups_per_comparable_phase']}
    phase=max(rate,key=rate.get) if rate else None
    signature=(len(rate)>=2 and rate[phase]>=config['repetition_min_fraction']
               and rate[phase]-min(rate.values())>=config['phase_contrast_min_fraction']
               and adjacent[phase]>0
               and 1-adjacent_equal[phase]/adjacent[phase]>=config['boundary_changes_min_fraction'])
    return dict(phase=phase,phase_groups=by_phase,comparable_phases=len(rate),phase_locked=signature)


def report_series(series, evidence, config):
    s=series.values
    times=sorted(series.labels)
    counts=Counter((b-a).total_seconds()/60 for a,b in zip(times,times[1:]))
    modal=counts.most_common(1)[0][0] if counts else None
    averaging=evidence.get('averaging_minutes',0)
    interval=averaging if 0<averaging<60 else config['sampling_minutes']
    screen=phase_screen(s,config,interval)
    if not s or evidence.get('quarantined'):
        gate=INSUFFICIENT
    elif averaging>=60:
        gate=HOURLY
    elif screen['phase_locked']:
        gate=NATIVE_CADENCE_REJECTED
    elif screen['comparable_phases']!=len(screen['phase_groups']) or len(set(s.values()))<2:
        gate=INSUFFICIENT
    elif 0<averaging<60 and modal==averaging and all(evidence.get(x) for x in (
            'actual_averaging_verified','anchor_verified','qc_verified','channel_verified',
            'permitted_use','independent_corroboration')):
        gate=OPERATIONAL if evidence.get('receipt_vintages_verified') else RETROSPECTIVE
    else:
        gate=VARIABLE
    return dict(labels=len(times),numeric_unique_times=len(s),unique_values=len(set(s.values())),
                missing_or_nonfinite=series.states['missing_or_nonfinite'],
                negative_numeric=series.states['negative_numeric'],identical_duplicates=series.states['identical_duplicates'],
                conflicting_labels=len(series.conflicts),modal_gap_min=modal,modal_gap_count=counts.get(modal,0),
                on_integer_grid=sum(abs(x-round(x))<1e-8 for x in s.values()),
                on_tenth_grid=sum(abs(x*10-round(x*10))<1e-8 for x in s.values()),
                phase_locked=screen['phase_locked'],cadence_gate=gate,
                phase_groups=json.dumps(screen['phase_groups'],separators=(',',':')),
                most_constant_comparable_phase=screen['phase'],comparable_phases=screen['comparable_phases'])
