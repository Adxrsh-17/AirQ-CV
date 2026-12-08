"""Sealed V6.6 experiment scope and common chronological utilities."""

from datetime import UTC, datetime
import json

from .contract import ROOT, digest
from .v65_common import CACHE as V65_CACHE


OUT=ROOT/'experiments/AIRQ_ASTRA_V6_6_FORECAST_INFORMATION_20261202'
CACHE=V65_CACHE.parent/'V6-6-Forecast-Information-20261202'
PROTOCOL=OUT/'V66_PROTOCOL.json'
HOURS=(24,48,72)


def scope():
    if digest(PROTOCOL)!=PROTOCOL.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Protocol seal changed')
    return json.loads(PROTOCOL.read_bytes())


def calendar(years,months,day0,day1,minute=0):
    return [datetime(y,m,d,0,minute,tzinfo=UTC) for y in years for m in months for d in range(day0,day1+1)]
