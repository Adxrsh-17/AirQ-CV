from V3_EXPORT_PIPELINE.v90_minimal import cost_choice


def test_three_footprints_selected_by_union_of_bytes():
    def pix(i):
        return dict(scanline=i,ground_pixel=4,centre_distance_km=i)
    rows,size,requests = cost_choice([(pix(0),{0,1}),(pix(1),{4}),(pix(2),{4}),(pix(3),{4})],10,49,3)
    assert [p['scanline'] for p in rows] == [1,2,3]
    assert (size,requests) == (9,1)
