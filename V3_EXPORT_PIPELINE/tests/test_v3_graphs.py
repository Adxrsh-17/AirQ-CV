from datetime import timedelta

import ee
from ee.apitestcase import ApiTestCase
import pytest

from V3_EXPORT_PIPELINE import covariates, remote
from V3_EXPORT_PIPELINE.contract import HERE, load_boundary, read_json, target_grid, utc


@pytest.fixture
def api():
    instance=ApiTestCase()
    instance.setUp()
    try:
        yield ee
    finally:
        instance.tearDown()


def test_l3_graph_serializes_through_ee_client(api,monkeypatch):
    cfg=read_json(HERE/"pilot.json")
    grid,_=target_grid(cfg,load_boundary())
    start=utc("2020-04-05T00:00:00Z")
    end=start+timedelta(days=5)
    p={"system:index":"demo","system:time_start":(start+timedelta(hours=5)).timestamp()*1000,
       "ORBIT":1234,"PRODUCT_ID":"S5P_OFFL_L2__SO2____20200405T040000_20200405T060000_01234_01_020000_20200411T123456"}
    monkeypatch.setattr(remote,"inventory",lambda *a:[{"properties":p}])
    img,fields,sources,_=remote.s5p_request(api,cfg["s5p"]["SO2"],grid,start,end,cfg)
    assert fields[0]=="column" and len(sources)==1
    graph=img.serialize()
    assert "Image.reduceResolution" in graph and "Image.unmask" in graph


def test_optical_and_weather_graphs_serialize(api,monkeypatch):
    cfg=read_json(HERE/"pilot.json")
    boundary=load_boundary()
    grid,_=target_grid(cfg,boundary)
    issue=utc("2022-11-11T00:00:00Z")
    (s2lo,s2hi),(wxlo,wxhi)=covariates.windows(issue,cfg)
    optical={"properties":{"system:index":"dummy","system:time_start":s2lo.timestamp()*1000,
                           "MGRS_TILE":"T44PMA","GENERATION_TIME":(s2lo+timedelta(days=3)).timestamp()*1000}}
    monkeypatch.setattr(covariates,"inventory",lambda *a:[optical])
    image,fields,accepted,excluded=covariates.optical_request(api,cfg["s2"],grid,s2lo,s2hi,issue)
    assert len(accepted)==1 and not excluded
    assert "NDMI" in fields and "Image.remap" in image.serialize()
    hourly=[{"properties":{"system:index":f"h{i}","system:time_start":
                          (wxlo+timedelta(hours=i)).timestamp()*1000}} for i in range(25)]
    monkeypatch.setattr(covariates,"inventory",lambda *a:hourly)
    monkeypatch.setattr(ee.Projection,"getInfo",lambda *a:
                        {"crs":"EPSG:4326","transform":[.25,0,-180,0,-.25,90]})
    image,fields,accepted,native=covariates.weather_request(api,cfg["weather"],grid,boundary,wxlo,wxhi,issue)
    assert len(accepted)==25 and native.transform[0]==.25
    assert fields[-1]=="total_precipitation" and "Image.updateMask" in image.serialize()
