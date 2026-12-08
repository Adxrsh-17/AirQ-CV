import io

import pytest

from V3_EXPORT_PIPELINE.v85_l2 import RangeReader


def test_aligned_range_reader_reuses_content_and_checks_extent():
    data=bytes(range(100))
    requested=[]
    def take(lo,hi):
        requested.append((lo,hi))
        return data[lo:hi+1]
    reader=RangeReader(len(data),16,take)
    reader.seek(13)
    assert reader.read(22)==data[13:35]
    assert requested==[(0,47)]
    reader.seek(-92,io.SEEK_END)
    assert reader.read(12)==data[8:20]
    assert requested==[(0,47)]
    with pytest.raises(ValueError):
        reader.seek(-1)
