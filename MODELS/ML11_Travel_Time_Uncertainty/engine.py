import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse, hashlib, json, time, shutil
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
P=Path(__file__).resolve().parent; D=P/'DATASETS'; S=P.parents[1]/'SAVED_MODELS'/'ML11'
N=['distance_km','traffic_index','historical_speed_kph','departure_hour','load_fraction']; C=['vehicle_type','weather','road_type']; F=N+C; Y='travel_minutes'; Q=[.1,.5,.9]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return pd.read_csv(D/(k+'.csv'))
def generate():
 src=P.parent/'ML01_Travel_Time_Prediction'/'DATASETS'
 for k in ['operational_records','train','validation','test','DATA_DICTIONARY']:shutil.copyfile(src/(k+'.csv'),D/(k+'.csv'))
 (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated operational trip records copied from ML01; identical chronological splits. Not commercial observations.','files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def fit(d,params):
 pre=ColumnTransformer([('numeric',SimpleImputer(strategy='median'),N),('categorical',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),C)]); x=pre.fit_transform(d[F]); models=[HistGradientBoostingRegressor(loss='quantile',quantile=q,random_state=11,early_stopping=False,**params).fit(x,d[Y]) for q in Q];return {'preprocessor':pre,'models':models,'quantiles':Q,'features':F}
def raw(m,d):return np.column_stack([z.predict(m['preprocessor'].transform(d[F])) for z in m['models']])
def predict(m,d):return np.maximum(0,np.sort(raw(m,d),axis=1))
def metrics(y,p):
 y=np.asarray(y);return {'pinball': [float(mean_pinball_loss(y,p[:,i],alpha=q)) for i,q in enumerate(Q)],'mean_pinball':float(np.mean([mean_pinball_loss(y,p[:,i],alpha=q) for i,q in enumerate(Q)])), 'coverage':float(np.mean((y>=p[:,0])&(y<=p[:,2]))),'width':float(np.mean(p[:,2]-p[:,0])),'median_mae':float(np.mean(abs(y-p[:,1]))),'below':float(np.mean(y<p[:,0])),'above':float(np.mean(y>p[:,2])),'interval_score':float(np.mean(p[:,2]-p[:,0]+10*np.maximum(p[:,0]-y,0)+10*np.maximum(y-p[:,2],0)))}
def baseline(a,d):
 def eta(x):return 60*x.distance_km.to_numpy()/np.maximum(x.historical_speed_kph.to_numpy(),1)
 offsets=np.quantile(a[Y]-eta(a),Q);return np.maximum(0,eta(d)[:,None]+offsets)
def train(source='supplied'):
 t=time.monotonic(); a,b,c=[read(k) for k in ['train','validation','test']]; configs=[dict(max_iter=60,max_leaf_nodes=15,learning_rate=.1),dict(max_iter=100,max_leaf_nodes=15,learning_rate=.1),dict(max_iter=80,max_leaf_nodes=31,learning_rate=.1)]; trials=[]; best=None
 for cfg in configs:
  m=fit(a,cfg); score=metrics(b[Y],predict(m,b)); trials.append(dict(**cfg,**score));
  if best is None or score['mean_pinball']<best[0]:best=(score['mean_pinball'],m,cfg)
 _,m,cfg=best; p=predict(m,c); r=raw(m,c); learning=[]
 for n in [1000,4000,8000,14000]:
  z=m if n==len(a) else fit(a.sample(n,random_state=11),cfg);learning.append({'records':n,**metrics(b[Y],predict(z,b))})
 rng=np.random.default_rng(11); imp=[]; original=metrics(b[Y],predict(m,b))['mean_pinball']
 for f in F:
  x=b.copy();x[f]=rng.permutation(x[f]);imp.append({'feature':f,'pinball_increase':metrics(b[Y],predict(m,x))['mean_pinball']-original})
 out=S/source;out.mkdir(parents=True,exist_ok=True);joblib.dump(m,out/'pipeline.joblib',compress=3); result={'test':metrics(c[Y],p),'baseline':metrics(c[Y],baseline(a,c)),'validation':metrics(b[Y],predict(m,b)),'raw_crossing_rate':float(np.mean(np.any(np.diff(r,axis=1)<0,axis=1))),'tuning':trials,'selected':cfg,'learning':learning,'importance':imp,'seconds':time.monotonic()-t,'sklearn':sklearn.__version__,'model_sha256':digest(out/'pipeline.joblib'),'data_manifest_sha256':digest(D/'manifest.json')};(out/'metadata.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result['test']));return result
def verify(source='supplied'):
 out=S/source; meta=json.loads((out/'metadata.json').read_text());assert digest(out/'pipeline.joblib')==meta['model_sha256'];assert digest(D/'manifest.json')==meta['data_manifest_sha256'];m=joblib.load(out/'pipeline.joblib');d=read('test'); p=predict(m,d);assert np.isfinite(p).all() and (np.diff(p,axis=1)>=0).all();assert np.isclose(metrics(d[Y],p)['mean_pinball'],meta['test']['mean_pinball']);print('ML11 verified');return meta
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['generate','train','verify']);ap.add_argument('--source',choices=['local','supplied'],default='local');args=ap.parse_args(); {'generate':lambda:generate(),'train':lambda:train(args.source),'verify':lambda:verify(args.source)}[args.action]()
