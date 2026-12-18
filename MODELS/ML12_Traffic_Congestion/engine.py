import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse, json, hashlib, time
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix,classification_report
P=Path(__file__).resolve().parent; D=P/'DATASETS'; S=P.parents[1]/'SAVED_MODELS'/'ML12'
N=['departure_hour','historical_speed_kph','upstream_occupancy','upstream_flow','incident_indicator','rain_indicator']; C=['road_type']; F=N+C; Y='congestion_class'; LABELS=['low','moderate','high']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return pd.read_csv(D/(k+'.csv'))
def generate():
 rng=np.random.default_rng(12); src=P.parent/'ML01_Travel_Time_Prediction'/'DATASETS'; parts=[]
 for k,n in [('train',3500),('validation',750),('test',750)]:
  a=pd.read_csv(src/(k+'.csv')).sample(n,random_state=12).sort_values('departure_time'); d=a[['trip_id','departure_time','departure_hour','historical_speed_kph','road_type']].copy(); traffic=np.clip(a.traffic_index.fillna(.45).to_numpy(),0,1); d['upstream_occupancy']=np.clip(.12+.65*traffic+rng.normal(0,.13,n),0,1); d['upstream_flow']=np.clip(350+1700*traffic-1000*traffic**2+rng.normal(0,180,n),0,None); d['incident_indicator']=rng.binomial(1,.05+.16*traffic); d['rain_indicator']=(a.weather=='rain').astype(int); latent=traffic+.10*d.incident_indicator+.04*d.rain_indicator+rng.normal(0,.09,n); d[Y]=np.select([latent<.35,latent<.65],LABELS[:2],default='high'); d.loc[rng.random(n)<.02,'upstream_occupancy']=np.nan; d.to_csv(D/(k+'.csv'),index=False); parts.append(d)
 pd.concat(parts).to_csv(D/'operational_records.csv',index=False)
 pd.DataFrame([(f,'input','upstream observation or departure context') for f in F]+[(Y,'target','generated downstream congestion category'),('trip_id','identifier','excluded'),('departure_time','identifier','chronological split')],columns=['field','role','description']).to_csv(D/'DATA_DICTIONARY.csv',index=False)
 (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated upstream observations and downstream congestion classes linked to ML01 trip IDs; not measured traffic.','files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def fit(d,params=None):
 pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),N),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),C)])
 est=LogisticRegression(max_iter=500,class_weight='balanced') if params is None else SVC(**params,class_weight='balanced',cache_size=128)
 return make_pipeline(pre,est).fit(d[F],d[Y])
def metrics(y,p):return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro')),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'confusion':confusion_matrix(y,p,labels=LABELS).tolist(),'report':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)}
def train(source='supplied'):
 t=time.monotonic(); a,b,c=[read(k) for k in ['train','validation','test']]; trials=[]; best=None
 for cfg in [dict(kernel='linear',C=1),dict(kernel='rbf',C=1,gamma='scale'),dict(kernel='rbf',C=4,gamma='scale')]:
  m=fit(a,cfg); score=metrics(b[Y],m.predict(b[F])); trials.append({'params':cfg,'macro_f1':score['macro_f1']});
  if best is None or score['macro_f1']>best[0]:best=(score['macro_f1'],m,cfg)
 _,m,cfg=best; learning=[]
 for n in [500,1000,2000,3500]:
  z=m if n==len(a) else fit(a.sample(n,random_state=12),cfg);learning.append({'records':n,'macro_f1':metrics(b[Y],z.predict(b[F]))['macro_f1']})
 rng=np.random.default_rng(12); imp=[]; original=metrics(b[Y],m.predict(b[F]))['macro_f1']
 for f in F:
  x=b.copy();x[f]=rng.permutation(x[f]);imp.append({'feature':f,'f1_drop':original-metrics(b[Y],m.predict(x[F]))['macro_f1']})
 out=S/source;out.mkdir(parents=True,exist_ok=True);joblib.dump(m,out/'pipeline.joblib',compress=3); result={'test':metrics(c[Y],m.predict(c[F])),'baseline':metrics(c[Y],fit(a).predict(c[F])),'validation':metrics(b[Y],m.predict(b[F])),'tuning':trials,'selected':cfg,'learning':learning,'importance':imp,'seconds':time.monotonic()-t,'sklearn':sklearn.__version__,'model_sha256':digest(out/'pipeline.joblib'),'data_manifest_sha256':digest(D/'manifest.json'),'features':F,'labels':LABELS,'support_vectors':int(sum(m[-1].n_support_))};(out/'metadata.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['test']));return result
def verify(source='supplied'):
 out=S/source; meta=json.loads((out/'metadata.json').read_text());assert digest(out/'pipeline.joblib')==meta['model_sha256'];assert digest(D/'manifest.json')==meta['data_manifest_sha256'];assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items());m=joblib.load(out/'pipeline.joblib');d=read('test');assert np.isclose(metrics(d[Y],m.predict(d[F]))['macro_f1'],meta['test']['macro_f1']);print('ML12 verified');return meta
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['generate','train','verify']);ap.add_argument('--source',choices=['local','supplied'],default='local');args=ap.parse_args();{'generate':generate,'train':lambda:train(args.source),'verify':lambda:verify(args.source)}[args.action]()
