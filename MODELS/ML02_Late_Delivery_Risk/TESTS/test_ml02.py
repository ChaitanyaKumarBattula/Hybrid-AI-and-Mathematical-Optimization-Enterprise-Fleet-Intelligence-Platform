import importlib.util,json
from pathlib import Path
import numpy as np, pandas as pd, pytest
p=Path(__file__).resolve().parents[1]/'engine.py'; spec=importlib.util.spec_from_file_location('ml02_engine',p); e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
def test_split():
    tr,va,te=e.load(); assert [len(x) for x in (tr,va,te)]==[14000,3000,3000]; assert len(set(tr.trip_id)|set(va.trip_id)|set(te.trip_id))==20000; assert tr.departure_time.max()<va.departure_time.min()<te.departure_time.min()
def test_no_leakage(): assert not {'actual_elapsed_minutes','travel_minutes','late','trip_id'}&set(e.X)
def test_labels():
    for d in e.load(): assert (d.late==(d.actual_elapsed_minutes>d.available_minutes).astype(int)).all()
def test_hashes_and_reload(): assert e.verify()['average_precision']>0
@pytest.fixture
def row(): return {k:None if pd.isna(v) else v for k,v in e.load()[2][e.X].iloc[0].to_dict().items()}
def test_prediction(row): assert 0<=e.predict(row)['probability']<=1
@pytest.mark.parametrize('key,value',[('distance_km',-1),('traffic_index',1.2),('available_minutes',0),('historical_speed_kph',None)])
def test_invalid(row,key,value):
    with pytest.raises(ValueError): e.predict({**row,key:value})
def test_missing_optional(row): assert 0<=e.predict({**row,'load_fraction':None})['probability']<=1
def test_unknown_category(row): assert 0<=e.predict({**row,'weather':'unknown'})['probability']<=1
def test_shared_trips():
    a=pd.read_csv(e.ROOT/'MODELS'/'ML01_Travel_Time_Prediction'/'DATASETS'/'operational_records.csv'); b=pd.read_csv(e.DATA/'operational_records.csv'); assert a.trip_id.equals(b.trip_id); assert np.allclose(a.travel_minutes,b.travel_minutes)
