import importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
p=Path(__file__).resolve().parents[1]/'engine.py'; spec=importlib.util.spec_from_file_location('ml04_engine',p); e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
def test_split():
    tr,va,te=[e.load(k) for k in ('train','validation','test')]; assert [len(tr),len(va),len(te)]==[14000,3000,3000]; assert tr.departure_time.max()<va.departure_time.min()<te.departure_time.min(); assert not set(tr.trip_id)&set(te.trip_id)
def test_dataset():
    d=e.load('operational_records'); assert d.trip_id.is_unique and (d[e.Y]>0).all(); assert e.Y not in e.X and 'travel_minutes' not in e.X
    assert set(d.trip_id)==set(pd.read_csv(e.ROOT/'MODELS'/'ML01_Travel_Time_Prediction'/'DATASETS'/'operational_records.csv').trip_id)
def test_hashes():
    m=json.loads((e.D/'manifest.json').read_text()); assert all(e.digest(e.D/k)==v for k,v in m['files'].items())
def test_reload(): e.verify('supplied')
def test_metrics():
    m=json.loads((e.P/'RESULTS'/'supplied'/'metrics.json').read_text()); p=pd.read_csv(e.P/'RESULTS'/'supplied'/'predictions.csv'); assert np.isclose(e.metrics(p.fuel_litres,p.prediction)['mae'],m['test']['mae']); assert m['test']['mae']<m['baseline']['mae']
def test_tuning():
    m=json.loads((e.P/'RESULTS'/'supplied'/'metrics.json').read_text()); t=pd.read_csv(e.P/'RESULTS'/'supplied'/'tuning.csv'); assert np.isclose(t.validation_mae.min(),m['validation_mae'])
def test_missing():
    model=joblib.load(e.ROOT/'SAVED_MODELS'/'ML04'/'supplied'/'pipeline.joblib'); row=e.load('test')[e.X].iloc[[0]].copy(); row['traffic_index']=np.nan; row['weather']=np.nan; assert np.isfinite(model.predict(row)).all()
def test_positive():
    p=pd.read_csv(e.P/'RESULTS'/'supplied'/'predictions.csv'); assert (p.prediction>0).all()
