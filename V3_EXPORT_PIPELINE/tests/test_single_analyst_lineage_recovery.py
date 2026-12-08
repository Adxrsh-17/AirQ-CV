from types import SimpleNamespace

import numpy as np
import pytest

from V3_EXPORT_PIPELINE import single_analyst_lineage_recovery as r


def test_only_missing_exact_versions_can_be_recovered():
    assert r.omitted_pins({"ok":1,"zero":2},{"ok":1})=={"zero":2}
    with pytest.raises(ValueError,match="exact-version subset"):
        r.omitted_pins({"ok":1,"zero":2},{"ok":2})
    with pytest.raises(ValueError,match="exact-version subset"):
        r.omitted_pins({"ok":1},{"ok":1,"new":2})


def test_alternate_order_keeps_active_inputs_in_original_order():
    class List(list):
        def cat(self, other):
            return List(self + other)

        def slice(self, start, stop):
            return self[start:stop]

    class Collection(List):
        def filterDate(self, start, end):
            return Collection(item for item in self if start <= item[1] < end)

        def sort(self, key):
            assert key == "system:index"
            return Collection(sorted(self))

        def toList(self, limit):
            return List(self[:limit])

    original = Collection([("c", 5), ("b", 5)])
    omitted = Collection([("a", 5), ("d", 8)])
    ordered = r.ActivePrefix(original, omitted).filterDate(5, 8).sort("system:index")
    assert ordered.toList(4) == [("b", 5), ("c", 5), ("a", 5)]
    assert ordered.toList(2) == [("b", 5), ("c", 5)]


def test_comparison_rejects_changed_float_bits_or_masks(tmp_path):
    a=tmp_path/"a.npz"
    b=tmp_path/"b.npz"
    data=np.array([np.nan,-0.,-1.],np.float32)
    np.savez(a,values=data,valid=np.isfinite(data))
    np.savez(b,values=data,valid=np.isfinite(data))
    r.exact_arrays(a,b)
    np.savez(b,values=np.array([np.nan,0.,-1.],np.float32),valid=np.isfinite(data))
    with pytest.raises(ValueError,match="differs"):
        r.exact_arrays(a,b)


def test_zero_proof_enforces_shape_count_and_missing_values(tmp_path):
    p=tmp_path/"solo.npz"
    shape=(5,1,1)
    grid=SimpleNamespace(shape=(1,1))
    np.savez(p,values=np.full(shape,np.nan),valid=np.zeros(shape,bool),contributor_count=np.zeros(shape,int))
    r.verify_zero_support(p,list(range(5)),grid,r.digest(p))
    np.savez(p,values=np.full(shape,np.nan),valid=np.zeros(shape,bool),contributor_count=np.ones(shape,int))
    with pytest.raises(ValueError,match="zero accepted"):
        r.verify_zero_support(p,list(range(5)),grid,r.digest(p))


def test_restoration_does_not_rename_pinned_images():
    class List:
        def cat(self,items):
            return ["retained",*items]
    class Collection:
        def filterBounds(self,region):
            assert region=="planned_region"
            return self
        def toList(self,limit):
            assert limit==2
            return List()
    result=r.RestoreAfterBounds(Collection(),["zero_support"],tuple,2,False).filterBounds("planned_region")
    assert result==("retained","zero_support")


def test_find_the_preserved_stage_for_the_exact_failure(tmp_path):
    row=dict(directory="s5p/2025-01-29/SO2")
    complete={"retained":1,"proven_zero":1}
    stage=tmp_path/"staging/one"
    failure=tmp_path/"attempts"/row["directory"]/"01.result.json"
    r.save_once(failure,dict(error=r.MISMATCH))
    sources=[dict(asset_id=s,properties={"system:version":v}) for s,v in complete.items()]
    r.save_once(stage/row["directory"]/"record.json",dict(source_records=sources[:1]))
    assert r.failed_render(tmp_path,row,complete)==(stage,failure,None)

    second=failure.with_name("02.result.json")
    rejected=tmp_path/"staging/two"/row["directory"]/"record.json"
    r.save_once(second,dict(error=f"{r.RASTER_MISMATCH}values"))
    r.save_once(rejected,dict(source_records=sources))
    assert r.failed_render(tmp_path,row,complete)==(stage,failure,dict(record=rejected,failure=second))

    r.save_once(failure.with_name("03.result.json"),dict(error=f"{r.RASTER_MISMATCH}values"))
    assert r.failed_render(tmp_path,row,complete) is None


def test_grouped_transport_recovers_each_solo_field_and_type_plane():
    source=np.arange(3*4*5*2*2).reshape(3,4,5,2,2)
    for i in range(4):
        recovered=r.group_payload(source.reshape(60,2,2),4,5,(2,2),i)
        np.testing.assert_array_equal(recovered.reshape(3,5,2,2),source[:,i])
