from urllib.parse import parse_qs,urlsplit

from V3_EXPORT_PIPELINE.v87_acquire import satellite_url


def test_satellite_catalog_request_is_vintage_and_region_bounded():
    url=satellite_url('NO2','2023-01-01','2023-04-01',{'chennai_domain':[79.6,12.6,80.8,13.8]})
    fields=parse_qs(urlsplit(url).query)
    query=fields['$filter'][0]
    assert 'S5P_OFFL_L2__NO2___' in query
    assert 'ContentDate/Start ge 2023-01-01T00:00:00Z' in query
    assert 'ContentDate/Start lt 2023-04-01T00:00:00Z' in query
    assert 'OData.CSC.Intersects' in query
    assert '$value' not in url and fields['$top']==['500']
