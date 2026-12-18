import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
P=Path(__file__).resolve().parent; D=P/'DATASETS'; S=P.parents[1]/'SAVED_MODELS'/'ML13'
N=['parcel_count','total_weight_kg','load_fraction','staff_count','queue_length','departure_hour']; C=['vehicle_type','depot_id','handling_type']; F=N+C; Y='loading_minutes'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return pd.read_csv(D/(k+'.csv'))
def generate():
 rng=np.random.default_rng(13); parts=[]; src=P.parent/'ML01_Travel_Time_Prediction'/'DATASETS'
 for k in ['train','validation','test']:
  a=pd.read_csv(src/(k+'.csv')); n=len(a); d=a[['trip_id','departure_time','departure_hour','vehicle_type','load_fraction']].copy(); load=d.load_fraction.fillna(.5).clip(0,1).to_numpy(); cap=d.vehicle_type.map({'truck':1500,'van':600,'bike':80}).fillna(900).to_numpy(); d['total_weight_kg']=np.maximum(1,cap*load*rng.uniform(.65,1,n)); d['parcel_count']=np.maximum(1,np.round(d.total_weight_kg/rng.uniform(3,18,n))).astype(int); d['staff_count']=rng.integers(1,7,n); d['queue_length']=rng.poisson(3+2*np.isin(d.departure_hour,[7,8,9,17,18])); d['depot_id']=rng.choice(['D01','D02','D03','D04'],n); d['handling_type']=rng.choice(['standard','fragile','pallet'],n,p=[.65,.2,.15]); factor=d.handling_type.map({'standard':1,'fragile':1.7,'pallet':.8}); mu=6+factor*(.65*d.parcel_count+.025*d.total_weight_kg)/np.sqrt(d.staff_count)+2.4*d.queue_length+ d.depot_id.map({'D01':0,'D02':3,'D03':7,'D04':2})+4*load**2; d[Y]=np.maximum(1,mu+rng.normal(0,2+.06*mu,n));
  for f in ['staff_count','queue_length','load_fraction']:d.loc[rng.random(n)<.02,f]=np.nan
  d.to_csv(D/(k+'.csv'),index=False); parts.append(d)
 pd.concat(parts).to_csv(D/'operational_records.csv',index=False)
 desc=['Number of packages','Shipment weight in kg','Capacity fraction at loading','Available loading workers','Queued vehicles at loading','Scheduled departure hour','Vehicle category','Fictional depot identifier','Cargo handling category']; pd.DataFrame(list(zip(F,['input']*len(F),desc))+[(Y,'target','Generated loading and queue duration in minutes'),('trip_id','identifier','Excluded from training'),('departure_time','identifier','Chronological partition')],columns=['field','role','description']).to_csv(D/'DATA_DICTIONARY.csv',index=False)
 (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated loading operations linked to ML01 trip identifiers; not commercially measured. Duration includes queue delay. Features are assumed available before loading.','files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def fit(d,cfg):
 pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),N),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),C)])
 return make_pipeline(pre,ExtraTreesRegressor(**cfg,random_state=13,n_jobs=2)).fit(d[F],d[Y])
def metrics(y,p):
 r=np.asarray(p)-np.asarray(y);return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),'bias':float(r.mean()),'p90_abs':float(np.quantile(abs(r),.9))}
def baseline(d):return 10+.4*d.parcel_count+.02*d.total_weight_kg+2*d.queue_length.fillna(3)
def train(source='supplied'):
 t=time.monotonic();a,b,c=[read(k) for k in ['train','validation','test']]; trials=[];best=None
 for cfg in [dict(n_estimators=40,max_depth=12,min_samples_leaf=4),dict(n_estimators=60,max_depth=18,min_samples_leaf=2),dict(n_estimators=40,max_depth=18,min_samples_leaf=6)]:
  m=fit(a,cfg); score=metrics(b[Y],m.predict(b[F]))['mae'];trials.append({'params':cfg,'mae':score})
  if best is None or score<best[0]:best=(score,m,cfg)
 _,m,cfg=best; learning=[]
 for n in [1000,4000,8000,14000]:
  z=m if n==len(a) else fit(a.sample(n,random_state=13),cfg);learning.append({'records':n,'mae':metrics(b[Y],z.predict(b[F]))['mae']})
 rng=np.random.default_rng(13); imp=[]; original=metrics(b[Y],m.predict(b[F]))['mae']
 for f in F:
  x=b.copy();x[f]=rng.permutation(x[f]);imp.append({'feature':f,'mae_increase':metrics(b[Y],m.predict(x[F]))['mae']-original})
 out=S/source;out.mkdir(parents=True,exist_ok=True);joblib.dump(m,out/'pipeline.joblib',compress=3); result={'test':metrics(c[Y],m.predict(c[F])),'baseline':metrics(c[Y],baseline(c)),'median_baseline':metrics(c[Y],np.full(len(c),a[Y].median())),'validation':metrics(b[Y],m.predict(b[F])),'tuning':trials,'selected':cfg,'learning':learning,'importance':imp,'seconds':time.monotonic()-t,'sklearn':sklearn.__version__,'model_sha256':digest(out/'pipeline.joblib'),'data_manifest_sha256':digest(D/'manifest.json'),'features':F,'target':Y};(out/'metadata.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['test']));return result
def verify(source='supplied'):
 out=S/source;meta=json.loads((out/'metadata.json').read_text());assert digest(out/'pipeline.joblib')==meta['model_sha256'];assert digest(D/'manifest.json')==meta['data_manifest_sha256'];assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items());m=joblib.load(out/'pipeline.joblib');d=read('test');p=m.predict(d[F]);assert np.all(p>0);assert all(np.isclose(v,meta['test'][k]) for k,v in metrics(d[Y],p).items());print('ML13 verified');return meta
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['generate','train','verify']);ap.add_argument('--source',choices=['local','supplied'],default='local');args=ap.parse_args();{'generate':generate,'train':lambda:train(args.source),'verify':lambda:verify(args.source)}[args.action]()
