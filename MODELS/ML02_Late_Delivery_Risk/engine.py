"""Pre-dispatch delivery risk using generated operational records, not commercial observations."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='2'
from pathlib import Path
import json,hashlib,time,argparse,platform
import numpy as np,pandas as pd,joblib,sklearn,xgboost
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; DATA=HERE/'DATASETS'; RESULTS=HERE/'RESULTS'; SEED=42
NUM=['distance_km','traffic_index','historical_speed_kph','departure_hour','load_fraction','available_minutes','stops_before','loading_delay_minutes']; CAT=['vehicle_type','weather','road_type']; X=NUM+CAT; Y='late'
def dump(p,v): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    base=ROOT/'MODELS'/'ML01_Travel_Time_Prediction'/'DATASETS'/'operational_records.csv'
    d=pd.read_csv(base); rng=np.random.default_rng(202); n=len(d)
    d['stops_before']=rng.integers(0,6,n); d['loading_delay_minutes']=rng.gamma(2,4,n)
    normal=60*d.distance_km/d.historical_speed_kph
    d['available_minutes']=np.maximum(8,normal*rng.uniform(1.25,2.1,n)+d.stops_before*8+rng.normal(8,12,n))
    d['actual_elapsed_minutes']=d.travel_minutes+d.stops_before*rng.uniform(5,12,n)+d.loading_delay_minutes+rng.gamma(2,2,n)
    d[Y]=(d.actual_elapsed_minutes>d.available_minutes).astype(int)
    d.loc[rng.choice(n,n//100,replace=False),'loading_delay_minutes']=np.nan
    DATA.mkdir(exist_ok=True); d.to_csv(DATA/'operational_records.csv',index=False)
    for name,part in zip(['train','validation','test'],[d.iloc[:int(n*.7)],d.iloc[int(n*.7):int(n*.85)],d.iloc[int(n*.85):]]): part.to_csv(DATA/f'{name}.csv',index=False)
    dump(DATA/'manifest.json',{'origin':'Programmatically generated schedule and delivery outcomes based on ML01 generated trip records; no commercial observations.','base_sha256':sha(base),'seed':202,'rows':n,'split':'Chronological 70/15/15','files':{p.name:sha(p) for p in DATA.glob('*.csv')}})
def load(): return [pd.read_csv(DATA/f'{s}.csv') for s in ('train','validation','test')]
def make(params=None,features=X,baseline=False):
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),[x for x in NUM if x in features]),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),[x for x in CAT if x in features])])
    model=LogisticRegression(max_iter=500,random_state=SEED) if baseline else XGBClassifier(n_jobs=2,random_state=SEED,tree_method='hist',eval_metric='logloss',**params)
    return Pipeline([('preprocess',pre),('model',model)])
def metrics(y,p,t=.5):
    z=p>=t; return dict(accuracy=float(accuracy_score(y,z)),precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z,zero_division=0)),f1=float(f1_score(y,z,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p)),mcc=float(matthews_corrcoef(y,z)),confusion_matrix=confusion_matrix(y,z,labels=[0,1]).tolist(),prevalence=float(np.mean(y)))
def train(source='local'):
    start=time.perf_counter(); tr,va,te=load(); out=RESULTS/source; out.mkdir(parents=True,exist_ok=True)
    configs=[dict(n_estimators=60,max_depth=3,learning_rate=.1),dict(n_estimators=100,max_depth=4,learning_rate=.08),dict(n_estimators=120,max_depth=5,learning_rate=.06)]; tuning=[]
    for par in configs:
        s=time.perf_counter(); m=make(par).fit(tr[X],tr[Y]); p=m.predict_proba(va[X])[:,1]; tuning.append({**par,'validation_ap':average_precision_score(va[Y],p),'validation_log_loss':log_loss(va[Y],p),'seconds':time.perf_counter()-s})
    best=max(tuning,key=lambda a:a['validation_ap']); par={k:best[k] for k in configs[0]}; m=make(par).fit(tr[X],tr[Y]); vp=m.predict_proba(va[X])[:,1]
    thresholds=[{'threshold':float(t),'f1':f1_score(va[Y],vp>=t,zero_division=0),'recall':recall_score(va[Y],vp>=t,zero_division=0),'precision':precision_score(va[Y],vp>=t,zero_division=0)} for t in np.linspace(.1,.9,33)]; threshold=max(thresholds,key=lambda a:a['f1'])['threshold']
    p=m.predict_proba(te[X])[:,1]; b=make(baseline=True).fit(tr[X],tr[Y]); bp=b.predict_proba(te[X])[:,1]; bv=b.predict_proba(va[X])[:,1]; bt=max(np.linspace(.1,.9,33),key=lambda t:f1_score(va[Y],bv>=t,zero_division=0))
    curves=[]
    for n in [1000,3000,7000,len(tr)]:
        d=tr.sample(n,random_state=SEED); a=make(par).fit(d[X],d[Y]); curves.append({'records':n,'train_ap':average_precision_score(d[Y],a.predict_proba(d[X])[:,1]),'validation_ap':average_precision_score(va[Y],a.predict_proba(va[X])[:,1])})
    sample=va.sample(700,random_state=SEED); perm=permutation_importance(m,sample[X],sample[Y],scoring='average_precision',n_repeats=3,random_state=SEED,n_jobs=1)
    pd.DataFrame({'feature':X,'ap_decrease':perm.importances_mean,'std':perm.importances_std}).to_csv(out/'importance.csv',index=False)
    ab=[]
    for col in ['available_minutes','distance_km','traffic_index']:
        f=[k for k in X if k!=col]; a=make(par,f).fit(tr[f],tr[Y]); ab.append({'removed':col,'validation_ap':average_precision_score(va[Y],a.predict_proba(va[f])[:,1])})
    ref=sample[X].copy(); dep=[]
    for g in np.linspace(.05,.95,19):
        ref['traffic_index']=g; dep.append({'traffic_index':g,'mean_probability':float(m.predict_proba(ref).mean(axis=0)[1])})
    for name,rows in [('tuning',tuning),('thresholds',thresholds),('learning_curve',curves),('ablation',ab),('partial_dependence',dep)]: pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    pred=te[['trip_id','road_type',Y]].copy(); pred['probability']=p; pred['baseline_probability']=bp; pred['decision']=(p>=threshold).astype(int); pred.to_csv(out/'predictions.csv',index=False)
    dest=ROOT/'SAVED_MODELS'/'ML02'/source; dest.mkdir(parents=True,exist_ok=True); art=dest/'pipeline.joblib'; joblib.dump(m,art,compress=3); assert np.allclose(p,joblib.load(art).predict_proba(te[X])[:,1]);
    meta={'source':source,'timestamp_utc':pd.Timestamp.now(tz='UTC').isoformat(),'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'seed':SEED,'threads':2,'rows':dict(train=len(tr),validation=len(va),test=len(te)),'features':X,'target':Y,'params':par,'threshold':threshold,'baseline_threshold':float(bt),'validation_ap':float(best['validation_ap']),'test_metrics':metrics(te[Y],p,threshold),'baseline_test_metrics':metrics(te[Y],bp,bt),'segment_metrics':{str(k):metrics(v[Y],v.probability,threshold) for k,v in pred.groupby('road_type') if v[Y].nunique()==2},'dataset_hashes':{q.name:sha(q) for q in DATA.glob('*.csv')},'artifact_sha256':sha(art),'artifact_bytes':art.stat().st_size,'seconds':time.perf_counter()-start,'provenance':'Programmatically generated operational simulation; not validated on commercial fleet observations.'}
    dump(dest/'metadata.json',meta); dump(out/'metrics.json',meta); return meta
def verify(source='supplied'):
    dest=ROOT/'SAVED_MODELS'/'ML02'/source; meta=json.loads((dest/'metadata.json').read_text()); art=dest/'pipeline.joblib'; assert sha(art)==meta['artifact_sha256']; assert all(sha(DATA/k)==v for k,v in meta['dataset_hashes'].items()); te=load()[2]; p=joblib.load(art).predict_proba(te[X])[:,1]; actual=metrics(te[Y],p,meta['threshold']); assert abs(actual['average_precision']-meta['test_metrics']['average_precision'])<1e-7; print(json.dumps(actual,indent=2)); return actual
def predict(values,source='supplied'):
    if set(values)!=set(X): raise ValueError('Exact feature schema required')
    bounds=dict(distance_km=(.1,150),traffic_index=(0,1),historical_speed_kph=(20,95),departure_hour=(0,23),load_fraction=(0,1),available_minutes=(1,2000),stops_before=(0,5),loading_delay_minutes=(0,120))
    for k,(lo,hi) in bounds.items():
        if values[k] is not None and not lo<=float(values[k])<=hi: raise ValueError(k+' out of range')
    for k in ['distance_km','historical_speed_kph','available_minutes']:
        if values[k] is None: raise ValueError(k+' required')
    dest=ROOT/'SAVED_MODELS'/'ML02'/source; meta=json.loads((dest/'metadata.json').read_text()); p=float(joblib.load(dest/'pipeline.joblib').predict_proba(pd.DataFrame([{k:np.nan if v is None else v for k,v in values.items()}]))[0,1]); return {'probability':p,'threshold':meta['threshold'],'late_risk_flag':p>=meta['threshold']}
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('action',choices=['generate','train','verify','predict']); a.add_argument('--source',choices=['supplied','local'],default='local'); a.add_argument('--input'); args=a.parse_args()
    if args.action=='generate': generate()
    elif args.action=='train': print(json.dumps(train(args.source),indent=2))
    elif args.action=='verify': verify(args.source)
    else: print(predict(json.loads(args.input),args.source))
