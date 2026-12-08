from datetime import UTC, datetime, timedelta
import io
from zipfile import ZipFile

import pytest

from V3_EXPORT_PIPELINE.v76_qualification import (
    active_position, hourly_mean, instant, one_hour_mean_interval, regional_field, scan_point, supported_quarters,
)
from V3_EXPORT_PIPELINE.v76_us_probe import grib2_length


def test_incomplete_hour_and_negative_measurements():
    end = datetime(2025, 4, 1, 10, tzinfo=UTC)
    quarters = {end-timedelta(minutes=15*n): value for n, value in enumerate((-7, -4, -3, 2), 1)}
    quarters[end] = 999
    assert hourly_mean(quarters,end) == -3
    quarters.pop(end-timedelta(hours=1))
    assert hourly_mean(quarters,end) is None


def test_source_codes_and_missingness_are_enforced():
    clock = instant('2025-04-01T10:00:00Z')
    base = dict(id_station='FR03027',polluant_id='39',label_polluant='Particules (PM2.5)',unite='µg-m3',
                temporalite='quart-horaire',date_debut=clock.isoformat(),validation='validée',valeur='-2')
    missing = dict(base,date_debut=(clock+timedelta(minutes=15)).isoformat(),validation='')
    values, audit = supported_quarters([base,missing],{'FR03027'},clock,clock+timedelta(hours=1))
    assert values['FR03027'] == {clock:-2}
    assert audit['FR03027']['unvalidated_or_empty'] == 1
    assert audit['FR03027']['negative_validated'] == 1
    for rows in ([base,base],[dict(base,unite='mg/m3')],[dict(base,polluant_id='24')]):
        with pytest.raises(ValueError):
            supported_quarters(rows,{'FR03027'},clock,clock+timedelta(hours=1))
    with pytest.raises(ValueError,match='UTC'):
        instant('2025-04-01T10:00:00')


def test_effective_station_position():
    old = dict(date_start='2024-01-01',date_end='2024-12-31')
    recent = dict(date_start='2025-01-01',date_end='')
    date = instant('2025-04-01T00:00:00Z').date()
    assert active_position([old,recent],date) is recent
    assert active_position([old],date) is None
    with pytest.raises(ValueError,match='Ambiguous'):
        active_position([recent,recent],date)


def point_fixture(shift=0, omit=False):
    archive = io.BytesIO()
    cycle = datetime(2025,4,1)
    with ZipFile(archive,'w') as z:
        z.writestr('station_list_20261204.csv','id;date_start;date_end\nFR03027;2024-01-01;\n')
        for method in ('raw','mos'):
            for band in range(2):
                rows = [f'station_id;datetime;lead_time_hour;species;conc_{method}_micrograms_per_m3']
                for lead in range(band*24,(band+1)*24):
                    if omit and lead == 5:
                        continue
                    timestamp = cycle + timedelta(hours=lead+shift)
                    rows.append(f'FR03027;{timestamp:%Y-%m-%d %H:%M};{lead};PM2.5;3')
                z.writestr(f'{method}_D{band}_PM25_hourly_2025-04-01_FR.csv','\n'.join(rows))
    return archive


def test_forecast_archive_enforces_valid_times_and_lead_coverage():
    forecasts, positions, panels = scan_point(point_fixture(),['2025-04-01'])
    assert forecasts['raw'] == forecasts['mos']
    assert len(forecasts['raw']) == 48 and len(panels) == 4
    assert 'FR03027' in positions
    with pytest.raises(ValueError,match='clock'):
        scan_point(point_fixture(shift=1),['2025-04-01'])
    with pytest.raises(ValueError,match='Partial'):
        scan_point(point_fixture(omit=True),['2025-04-01'])


def test_grib_message_limit_is_bounded_from_indicator():
    header = b'GRIB'+bytes((0,0,0,2))+(822_883).to_bytes(8,'big')
    assert grib2_length(header) == 822_883
    with pytest.raises(ValueError,match='indicator'):
        grib2_length(header[:15])


def test_grib_mean_reference_and_end_are_distinct():
    section = bytes.fromhex('0000003a04000000080dc10200d30000000100000000680400002710ff000000000007e904010d0000010000000000020100000001ff00000000')
    message = b'GRIB'+bytes((0,0,0,2))+(20+len(section)).to_bytes(8,'big')+section+b'7777'
    issue = instant('2025-04-01T12:00:00Z')
    assert one_hour_mean_interval(message,issue) == (issue,issue+timedelta(hours=1))
    with pytest.raises(ValueError,match='clocks'):
        one_hour_mean_interval(message,issue-timedelta(hours=1))


def test_regional_grib_distinguishes_species_with_same_mass_density_label():
    tags = dict(GRIB_IDS='CENTER=85(Toulouse) SUBCENTER=2 TYPE=1(Forecast)',GRIB_PDS_PDTN='40',
                GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES='20 0 62006 2',
                GRIB_SHORT_NAME='0-SFC',GRIB_UNIT='[kg/(m^3)]')
    assert regional_field(tags) == 'pm2.5_sulphate'
    assert regional_field(dict(tags,GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES='20 0 5 2')) == 'nitrogen_dioxide'
    with pytest.raises(ValueError,match='Unexpected'):
        regional_field(dict(tags,GRIB_IDS='CENTER=85(Toulouse) SUBCENTER=1 TYPE=1(Forecast)'))
