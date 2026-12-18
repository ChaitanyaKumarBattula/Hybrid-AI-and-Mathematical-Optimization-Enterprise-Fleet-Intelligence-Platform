import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,joblib
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,fbeta_score,confusion_matrix
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=61
X=['fuel_per_100km','distance_km','traffic_index','historical_speed_kph','load_fraction','vehicle_age_years','gradient_pct','truck']; Y='injected_event'
DESC=['Observed fuel litres per 100 km','Trip distance in km','Expected congestion index','Historical road speed in km/h','Load fraction','Vehicle age in years','Road gradient percent','Truck indicator']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return pd.read_csv(D/f'{n}.csv')
def generate():
 rng=np.random.default_rng(SEED); base=pd.read_csv(ROOT/'MODELS/ML04_Fuel_Consumption/DATASETS/operational_records.csv').sort_values('departure_time'); base=base.dropna(subset=['fuel_litres','distance_km']).query('distance_km > 0').iloc[:10000].copy(); n=len(base); assert n==10000
 d=base[['trip_id','departure_time']+X[1:-1]].copy(); d['truck']=(base.vehicle_type=='truck').astype(int); rate=100*base.fuel_litres/base.distance_km; y=rng.random(n)<np.where(np.arange(n)>=8500,.10,.06); kind=rng.choice(['excess','underreading'],n,p=[.8,.2]); multiplier=np.where(kind=='excess',rng.uniform(1.25,2.1,n),rng.uniform(.35,.75,n)); d[X[0]]=rate*np.where(y,multiplier,1); d[Y]=y.astype(int); d['event_type']=np.where(y,kind,'none'); d=d.reset_index(drop=True)
 for f in X[1:-1]:d.loc[rng.random(n)<.01,f]=np.nan
 for name,a in [('operational_records',d),('train',d.iloc[:7000]),('validation',d.iloc[7000:8500]),('test',d.iloc[8500:])]:a.to_csv(D/f'{name}.csv',index=False)
 pd.DataFrame({'variable':X+[Y,'event_type','trip_id','departure_time'],'definition':DESC+['Controlled injected event','Injected event category','ML04 trip key','Departure timestamp'],'role':['input']*len(X)+['evaluation','evaluation','identifier','time']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
 (D/'manifest.json').write_text(json.dumps({'seed':SEED,'provenance':'Programmatically generated ML04 trip records with controlled fuel-rate perturbations; no measured fleet data. Labels excluded from fitting. Chronological splits.','files':{p.name:digest(p) for p in sorted(D.glob('*.csv'))}},indent=2))
def pipe(k,fs=X):return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LocalOutlierFactor(n_neighbors=k,novelty=True,n_jobs=2))
def scores(m,d,fs=X):return -m.score_samples(d[fs])
def metrics(y,s,t):
 p=s>=t; cm=confusion_matrix(y,p,labels=[0,1]);return dict(roc_auc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),false_alarm_rate=float(cm[0,1]/cm[0].sum()),confusion_matrix=cm.tolist())
def thresholds(y,s):
 ts=np.unique(np.quantile(s,np.linspace(.70,.99,50)));return pd.DataFrame({'threshold':ts,'f2':[fbeta_score(y,s>=t,beta=2,zero_division=0) for t in ts]})
def train(source):
 start=time.monotonic();tr,va,te=map(read,['train','validation','test']);out=P/'RESULTS'/source;out.mkdir(parents=True,exist_ok=True);dest=ROOT/'SAVED_MODELS'/'ML16'/source;dest.mkdir(parents=True,exist_ok=True)
 rows=[];best=None
 for k in [15,30,60]:
  m=pipe(k).fit(tr[X]);ap=average_precision_score(va[Y],scores(m,va));rows.append(dict(neighbors=k,validation_ap=ap))
  if best is None or ap>best[0]:best=(ap,k,m)
 ap,k,m=best;pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False);vs=scores(m,va);ts=thresholds(va[Y],vs);ts.to_csv(out/'thresholds.csv',index=False);t=float(ts.loc[ts.f2.idxmax(),'threshold'])
 lc=[]
 for n in [500,2000,4000,7000]:
  q=pipe(k).fit(tr.sample(n,random_state=SEED)[X]);lc.append(dict(records=n,validation_ap=average_precision_score(va[Y],scores(q,va))))
 pd.DataFrame(lc).to_csv(out/'learning_curve.csv',index=False)
 rng=np.random.default_rng(SEED);imp=[];ab=[]
 for f in X:
  v=va.copy();v[f]=rng.permutation(v[f]);imp.append(dict(feature=f,importance=ap-average_precision_score(va[Y],scores(m,v))));fs=[x for x in X if x!=f];q=pipe(k).fit(tr[fs]);ab.append(dict(removed=f,validation_ap=average_precision_score(va[Y],scores(q,va,fs))))
 pd.DataFrame(imp).to_csv(out/'importance.csv',index=False);pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
 med=float(tr[X[0]].median());mad=float((tr[X[0]]-med).abs().median());z=lambda d:((d[X[0]].fillna(med)-med).abs()/max(mad,1e-8)).to_numpy();bs=z(va);bt=thresholds(va[Y],bs);bt=float(bt.loc[bt.f2.idxmax(),'threshold']);s=scores(m,te);pred=te[['trip_id','departure_time',Y,'event_type']].copy();pred['score']=s;pred['baseline_score']=z(te);pred['alert']=(s>=t).astype(int);pred.to_csv(out/'predictions.csv',index=False);pred.groupby('event_type').agg(records=(Y,'size'),alert_rate=('alert','mean'),mean_score=('score','mean')).to_csv(out/'event_breakdown.csv');joblib.dump(m,dest/'pipeline.joblib',compress=3)
 meta=dict(model='Local Outlier Factor (novelty=True)',source=source,features=X,threshold=t,baseline_threshold=bt,neighbors=k,validation_ap=ap,test=metrics(te[Y],s,t),baseline=metrics(te[Y],z(te),bt),records=[len(tr),len(va),len(te)],prevalence=[float(d[Y].mean()) for d in [tr,va,te]],seconds=time.monotonic()-start,artifact_sha256=digest(dest/'pipeline.joblib'),artifact_bytes=(dest/'pipeline.joblib').stat().st_size,dataset_manifest_sha256=digest(D/'manifest.json'),python=platform.python_version(),sklearn=__import__('sklearn').__version__,provenance='Generated records; advisory only; training includes injected events without using labels; validation labels select parameters and threshold. Scores are not probabilities.')
 for f in [out/'metrics.json',dest/'metadata.json']:f.write_text(json.dumps(meta,indent=2))
 print(json.dumps(meta,indent=2));return meta
def verify(source='supplied'):
 dest=ROOT/'SAVED_MODELS'/'ML16'/source;meta=json.loads((dest/'metadata.json').read_text());assert digest(dest/'pipeline.joblib')==meta['artifact_sha256'];assert digest(D/'manifest.json')==meta['dataset_manifest_sha256'];assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items());m=joblib.load(dest/'pipeline.joblib');te=read('test');s=scores(m,te);ref=pd.read_csv(P/'RESULTS'/source/'predictions.csv');assert np.allclose(s,ref.score);assert np.isclose(metrics(te[Y],s,meta['threshold'])['average_precision'],meta['test']['average_precision']);print('ML16 verification passed');return meta
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='local');a=p.parse_args();{'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
