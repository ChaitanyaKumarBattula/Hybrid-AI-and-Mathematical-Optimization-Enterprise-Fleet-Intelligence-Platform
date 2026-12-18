import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import engine as e
import numpy as np,pytest,json

def test_splits():
    tr,va,te=e.load(); assert [len(tr),len(va),len(te)]==[14000,3000,3000]; assert all(d.trip_id.is_unique for d in (tr,va,te)); assert not(set(tr.trip_id)&set(va.trip_id) or set(tr.trip_id)&set(te.trip_id) or set(va.trip_id)&set(te.trip_id)); assert max(tr.departure_time)<min(va.departure_time) and max(va.departure_time)<min(te.departure_time)
def test_data_integrity():
    m=json.loads((e.DATA/'manifest.json').read_text()); assert all(e.sha(e.DATA/k)==v for k,v in m['files'].items())
def test_no_leakage(): assert not set([e.Y,'trip_id','departure_time'])&set(e.X)
def test_artifact(): assert e.verify()['mae']<10
def test_baseline():
    m=json.loads((e.RESULTS/'supplied/metrics.json').read_text()); assert m['test_metrics']['mae']<m['baseline_test_metrics']['mae']
BASE=dict(distance_km=45,traffic_index=.3,historical_speed_kph=55,departure_hour=10,load_fraction=.5,vehicle_type='truck',weather='clear',road_type='rural')
@pytest.mark.parametrize('changes',[{}, {'weather':None},{'vehicle_type':'new'},{'traffic_index':None},{'distance_km':150}])
def test_prediction(changes): assert np.isfinite(e.predict({**BASE,**changes})) and e.predict({**BASE,**changes})>0
@pytest.mark.parametrize('changes',[{'distance_km':-1},{'historical_speed_kph':0},{'traffic_index':1.5},{'departure_hour':24},{'load_fraction':-1},{'distance_km':None}])
def test_bad_input(changes):
    with pytest.raises(ValueError): e.predict({**BASE,**changes})
def test_missing_field():
    with pytest.raises(ValueError): e.predict({k:v for k,v in BASE.items() if k!='weather'})
