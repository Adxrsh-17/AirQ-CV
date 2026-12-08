from types import SimpleNamespace

import pytest

from V3_EXPORT_PIPELINE.v86_acquire import orbit_key, sparse_field


def test_original_so2_version_and_exact_orbit_are_required():
    key = 'OFFL/L2__SO2___/2023/08/25/S5P_OFFL_L2__SO2____20230825T063323_20230825T081453_30388_03_020500_20230827T053957.nc'
    fixture = lambda name: SimpleNamespace(call=lambda *args: ({'code': 200}, f'<List><Key>{name}</Key></List>'.encode()))
    assert orbit_key(fixture(key), 'SO2', '2023-08-25', '30388') == key
    with pytest.raises(ValueError):
        orbit_key(fixture(key.replace('020500','020700')), 'SO2', '2023-08-25', '30388')
    with pytest.raises(ValueError):
        orbit_key(fixture(key), 'SO2', '2023-08-25', '30389')


def test_sparse_only_decodes_preselected_coordinates():
    class Data:
        shape = (1, 2, 2, 3)
        attrs = {'units': '1'}
        name = '/PRODUCT/averaging_kernel'

        def __getitem__(self, indices):
            assert indices == (0, 1, 0)
            return [1, 2, 3]

    rows = [{'scanline': 1, 'ground_pixel': 0}]
    result = sparse_field({'PRODUCT': {'averaging_kernel': Data()}}, 'averaging_kernel', rows, [1, 2, 2])
    assert result['varying'] == 'footprint'
    assert rows[0]['averaging_kernel'] == [1, 2, 3]
