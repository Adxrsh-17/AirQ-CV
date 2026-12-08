from V3_EXPORT_PIPELINE.v91_kernel import cheapest, combine, subtract


def test_exact_chunk_cost_subtracts_cache_and_shares_compressed_bytes():
    assert combine([(9,11),(0,4),(3,8)]) == [(0,8),(9,11)]
    assert subtract([(1,15)],[(0,2),(4,11),(14,18)]) == [(2,4),(11,14)]
    situations = [(dict(centre_distance_km=i,scanline=i,ground_pixel=0), [chunk])
                  for i,chunk in enumerate([(0,10),(0,10),(10,12),(10,12)])]
    cost,gaps,_ = cheapest(situations,[(11,12)],2)
    assert cost[:2] == (1,1)
    assert gaps == [(10,11)]
