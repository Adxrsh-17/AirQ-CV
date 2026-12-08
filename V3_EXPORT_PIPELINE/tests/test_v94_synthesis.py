from V3_EXPORT_PIPELINE.v94_synthesis import eligible,latest


def test_keeps_column_evidence_even_if_surface_filter_does_not_accept_it():
    assert eligible({'target_kind':'S5P column','cohort':'Frozen validation','species':'SO2'})
    assert not eligible({'target_kind':'surface','cohort':'Unknown','species':'SO2'})


def test_separates_input_availability_and_same_input_representation():
    rows=latest()
    assert {r['evidence_status'] for r in rows}=={'SIMULATED_AVAILABILITY','EQUAL_AVAILABILITY_TEST'}
    assert {r['horizon_unit'] for r in rows}=={'hours'}
    assert all(r['relative_MSE_skill'] and r['interval_low'] for r in rows)
