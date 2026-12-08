import numpy as np

from V3_EXPORT_PIPELINE.v89_native import selection


def test_supplement_does_not_move_qafloor_or_use_centre_pixels():
    lat = np.full((3, 3), 13.0827)
    lon = np.array([[79.5, 79.5, 79.5], [79.5, 80.2707, 80.635], [79.5, 79.5, 79.5]])
    qa = np.full((3, 3), 0.75)
    qa[1, 1:] = [0.9, 0.8]
    picks, _, _, _ = selection(lat, lon, qa, 0, 0, [13.0827, 80.2707], 45, .75, 12)
    assert len(picks) == 2
    assert len([p for p in picks if p['centre_distance_km']>30]) == 1
