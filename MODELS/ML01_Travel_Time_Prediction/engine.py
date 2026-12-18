"""CPU-bounded travel-time study using programmatically generated operational records."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import hashlib,json,time,platform,argparse
from datetime import datetime,timezone
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; DATA=HERE/'DATASETS'; RESULTS=HERE/'RESULTS'; CHARTS=HERE/'CHARTS'
NUM=['distance_km','traffic_index','historical_speed_kph','departure_hour','load_fraction']; CAT=['vehicle_type','weather','road_type']; X=NUM+CAT; Y='travel_minutes'; SEED=42

def dump(p,o): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(o,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def generate(n=20000):
    rng=np.random.default_rng(SEED); t=pd.date_range('2024-01-01',periods=n,freq='45min'); hour=t.hour.to_numpy(); day=t.dayofweek.to_numpy()
    distance=rng.uniform(3,150,n); road=rng.choice(['urban','highway','rural'],n,p=[.5,.35,.15]); vehicle=rng.choice(['van','truck','light_truck'],n); weather=rng.choice(['clear','rain','fog'],n,p=[.76,.20,.04]); load=rng.beta(2,2,n)
    peak=np.isin(hour,[7,8,9,16,17,18])*(day<5); traffic=np.clip(rng.beta(2,5,n)+.28*peak+.12*(road=='urban'),0,1)
    speed=np.clip(np.select([road=='urban',road=='highway'],[38,78],default=54)+rng.normal(0,4,n),20,95)
    drift=np.where(np.arange(n)>=int(n*.85),1.035,1.)
    effective=speed*(1-.48*traffic**1.3)*(1-.13*(weather=='rain')-.20*(weather=='fog'))*(1-.09*load*(vehicle=='truck'))
    travel=np.maximum(1,60*distance/effective*drift+3*(road=='urban')+rng.normal(0,2+.035*distance,n)+rng.exponential(3,n)*(rng.random(n)<.04))
    df=pd.DataFrame(dict(trip_id=[f'T{i:06}' for i in range(n)],departure_time=t.astype(str),distance_km=distance,traffic_index=traffic,historical_speed_kph=speed,departure_hour=hour,load_fraction=load,vehicle_type=vehicle,weather=weather,road_type=road,travel_minutes=travel))
    for col in ['traffic_index','load_fraction','weather']: df.loc[rng.choice(n,int(n*.015),replace=False),col]=np.nan
    DATA.mkdir(parents=True,exist_ok=True)
    df.to_csv(DATA/'operational_records.csv',index=False)
    for name,part in zip(['train','validation','test'],[df.iloc[:int(n*.7)],df.iloc[int(n*.7):int(n*.85)],df.iloc[int(n*.85):]]): part.to_csv(DATA/f'{name}.csv',index=False)
    dump(DATA/'manifest.json',{'origin':'Programmatically generated operational simulation; no commercial fleet observations. Relationships and noise are assumptions in generate().','seed':SEED,'records':n,'split':'Chronological 70/15/15; final period includes modest drift','files':{p.name:sha(p) for p in DATA.glob('*.csv')}})

def load(): return [pd.read_csv(DATA/f'{s}.csv') for s in ('train','validation','test')]
def make(params,features=X):
    pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),[x for x in NUM if x in features]),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),[x for x in CAT if x in features])])
    return Pipeline([('preprocess',pre),('model',RandomForestRegressor(random_state=SEED,n_jobs=2,**params))])
def metrics(y,p):
    e=np.asarray(p)-np.asarray(y); return dict(mae=float(mean_absolute_error(y,p)),rmse=float(mean_squared_error(y,p)**.5),r2=float(r2_score(y,p)),median_ae=float(np.median(abs(e))),bias=float(e.mean()),p90_ae=float(np.quantile(abs(e),.9)))
def baseline(d): return 60*d.distance_km/d.historical_speed_kph

def train(source='local'):
    start=time.perf_counter(); tr,va,te=load(); out=RESULTS/source; out.mkdir(parents=True,exist_ok=True)
    configs=[dict(n_estimators=30,max_depth=10,min_samples_leaf=4),dict(n_estimators=40,max_depth=15,min_samples_leaf=3),dict(n_estimators=50,max_depth=18,min_samples_leaf=2)]; tuning=[]
    with threadpool_limits(2):
        for params in configs:
            s=time.perf_counter(); m=make(params).fit(tr[X],tr[Y]); tuning.append({**params,'validation_mae':metrics(va[Y],m.predict(va[X]))['mae'],'train_mae':metrics(tr[Y],m.predict(tr[X]))['mae'],'seconds':time.perf_counter()-s})
        best=min(tuning,key=lambda d:d['validation_mae']); params={k:best[k] for k in configs[0]}; m=make(params).fit(tr[X],tr[Y]); pred=m.predict(te[X]); report=metrics(te[Y],pred)
        curves=[]
        for n in [1000,3000,7000,len(tr)]:
            d=tr.sample(n,random_state=SEED); a=make(params).fit(d[X],d[Y]); curves.append(dict(records=n,train_mae=metrics(d[Y],a.predict(d[X]))['mae'],validation_mae=metrics(va[Y],a.predict(va[X]))['mae']))
        sample=va.sample(700,random_state=SEED); perm=permutation_importance(m,sample[X],sample[Y],scoring='neg_mean_absolute_error',n_repeats=3,random_state=SEED,n_jobs=1)
        pd.DataFrame({'feature':X,'mae_increase':perm.importances_mean,'std':perm.importances_std}).to_csv(out/'importance.csv',index=False)
        ab=[]
        for col in ['distance_km','traffic_index','historical_speed_kph']:
            f=[x for x in X if x!=col]; a=make(params,f).fit(tr[f],tr[Y]); ab.append({'removed':col,'validation_mae':metrics(va[Y],a.predict(va[f]))['mae']})
        pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
        ref=sample[X].copy(); dep=[]
        for g in np.linspace(.05,.95,19):
            ref['traffic_index']=g; dep.append({'traffic_index':g,'mean_prediction':float(m.predict(ref).mean())})
        pd.DataFrame(dep).to_csv(out/'partial_dependence.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False); pd.DataFrame(curves).to_csv(out/'learning_curve.csv',index=False)
    p=te[['trip_id','road_type','distance_km','traffic_index',Y]].copy(); p['prediction']=pred; p['residual']=pred-te[Y]; p.to_csv(out/'predictions.csv',index=False)
    segments={str(k):metrics(v[Y],v.prediction) for k,v in p.groupby('road_type')}
    dest=ROOT/'SAVED_MODELS'/'ML01'/source; dest.mkdir(parents=True,exist_ok=True); artifact=dest/'pipeline.joblib'; joblib.dump(m,artifact,compress=3)
    assert np.allclose(pred,joblib.load(artifact).predict(te[X])); assert np.isfinite(pred).all() and (pred>0).all()
    meta={'source':source,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'sklearn':sklearn.__version__,'platform':platform.platform(),'seed':SEED,'threads':2,'rows':{'train':len(tr),'validation':len(va),'test':len(te)},'features':X,'target':Y,'params':params,'test_metrics':report,'baseline_test_metrics':metrics(te[Y],baseline(te)),'validation_mae':best['validation_mae'],'segment_metrics':segments,'dataset_hashes':{p.name:sha(p) for p in DATA.glob('*.csv')},'artifact_sha256':sha(artifact),'artifact_bytes':artifact.stat().st_size,'seconds':time.perf_counter()-start,'reload_verified':True,'provenance':'Programmatically generated operational simulation; results do not establish commercial fleet accuracy.'}
    dump(dest/'metadata.json',meta); dump(out/'metrics.json',meta); return meta

def verify(source='supplied'):
    d=ROOT/'SAVED_MODELS'/'ML01'/source; p=d/'pipeline.joblib'; meta=json.loads((d/'metadata.json').read_text()); assert sha(p)==meta['artifact_sha256']; assert all(sha(DATA/k)==v for k,v in meta['dataset_hashes'].items()); te=load()[2]; actual=metrics(te[Y],joblib.load(p).predict(te[X])); assert abs(actual['mae']-meta['test_metrics']['mae'])<1e-7; print(json.dumps(actual,indent=2)); return actual

def predict(values,source='supplied'):
    if set(values)!=set(X): raise ValueError('Expected exactly '+', '.join(X))
    bounds={'distance_km':(0.1,150),'traffic_index':(0,1),'historical_speed_kph':(20,95),'departure_hour':(0,23),'load_fraction':(0,1)}
    for k,(lo,hi) in bounds.items():
        if values[k] is not None and not lo<=float(values[k])<=hi: raise ValueError(f'{k} out of range')
    if values['distance_km'] is None or values['historical_speed_kph'] is None: raise ValueError('Distance and historical speed required')
    frame=pd.DataFrame([{k:(np.nan if v is None else v) for k,v in values.items()}])
    return float(joblib.load(ROOT/'SAVED_MODELS'/'ML01'/source/'pipeline.joblib').predict(frame)[0])
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('action',choices=['generate','train','verify','predict']); a.add_argument('--source',choices=['supplied','local'],default='local'); a.add_argument('--input'); args=a.parse_args()
    if args.action=='generate': generate()
    elif args.action=='train': print(json.dumps(train(args.source),indent=2))
    elif args.action=='verify': verify(args.source)
    else: print(predict(json.loads(args.input),args.source))
