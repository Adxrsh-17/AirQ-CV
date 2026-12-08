from datetime import datetime

import pytest

from V3_EXPORT_PIPELINE.v85_acquire import aqs, catalog_url


def test_public_site_query_preserves_id_and_calendar_year():
    base='https://aqs.epa.gov/data/api'
    d=datetime(2024,2,5)
    url=aqs(base,'sampleData','171851001','42401',d,d)
    assert 'state=17&county=185&site=1001' in url
    with pytest.raises(ValueError):
        aqs(base,'sampleData','171851001','42401',d,datetime(2025,2,5))


def test_satellite_query_selects_metadata_only_and_offline_product():
    source={'work_domain':[79.6,12.6,80.8,13.8],'products':{'NO2':'L2__NO2___'},
            'sites':{'catalogue':'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'}}
    query=catalog_url(source,'NO2','2023-08-22')
    assert 'S5P_OFFL_L2__NO2___' in query and 'GeoFootprint' in query and '2023-08-23' in query
    assert '%24value' not in query
