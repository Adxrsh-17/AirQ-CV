from V3_EXPORT_PIPELINE.contract import ROOT
from V3_EXPORT_PIPELINE.v91_matrix import row


def test_column_and_surface_evidence_stay_physically_distinct():
    values = ('100','10','1','2','.5','.3','B2','0','','')
    data = ROOT/'AGENTS.md'
    column = row('SO2','S5P column','mol m-2','5','days','old','B2',values,data)
    surface = row('SO2','surface','ug m-3','6','hours','recent','raw',values,data)
    assert column['next_experiment']!=surface['next_experiment']
    assert column['anomaly_definition']!=surface['anomaly_definition']
    assert column['method_role']==surface['method_role']=='control'
