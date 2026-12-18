import importlib.util,json
from pathlib import Path
import pandas as pd,numpy as np,joblib
p=Path(__file__).resolve().parents[1];spec=importlib.util.spec_from_file_location('ml13_engine',p/'engine.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
def test_manifest():assert all(e.digest(e.D/k)==v for k,v in json.loads((e.D/'manifest.json').read_text())['files'].items())
def test_split():
 a,b,c=[e.read(k) for k in ['train','validation','test']];assert [len(x) for x in [a,b,c]]==[14000,3000,3000];assert a.departure_time.max()<b.departure_time.min() and b.departure_time.max()<c.departure_time.min();assert pd.concat([a,b,c]).trip_id.is_unique
def test_features():assert not set(e.F)&{'trip_id','departure_time',e.Y,'travel_minutes'}
def test_reload():e.verify('supplied')
def test_positive():
 m=joblib.load(e.S/'supplied'/'pipeline.joblib');assert np.all(m.predict(e.read('test')[e.F])>0)
def test_missing():
 m=joblib.load(e.S/'supplied'/'pipeline.joblib');x=e.read('test').iloc[:3].copy();x['staff_count']=np.nan;x['depot_id']='unseen';assert np.isfinite(m.predict(x[e.F])).all()
def test_metrics():assert e.metrics([1,2],[1,2])['mae']==0
def test_linkage():
 for k in ['train','validation','test']:assert set(e.read(k).trip_id)==set(pd.read_csv(e.P.parent/'ML01_Travel_Time_Prediction'/'DATASETS'/(k+'.csv')).trip_id)
