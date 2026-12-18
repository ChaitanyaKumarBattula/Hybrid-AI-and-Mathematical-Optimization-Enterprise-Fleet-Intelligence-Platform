import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,joblib,lightgbm
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,log_loss
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; S=ROOT/'SAVED_MODELS'/'ML14'; Y='cancelled_before_dispatch'; SEED=144
N=['order_value_inr','promised_wait_hours','prior_cancel_fraction','stock_availability','distance_km','order_hour','customer_tenure_days','payment_confirmed']; C=['channel','payment_method','priority']; X=N+C

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k): return pd.read_csv(D/(k+'.csv'))
def generate():
 rng=np.random.default_rng(SEED); frames=[]
 for name,n in [('train',17500),('validation',3750),('test',3750)]:
  d=pd.DataFrame({'order_id':[f'O{len(pd.concat(frames)) if frames else 0:05d}-{i:05d}' for i in range(n)]})
  d['order_time']=pd.date_range(pd.Timestamp('2024-01-01')+pd.Timedelta(hours=sum(len(f) for f in frames)),periods=n,freq='h')
  d['order_value_inr']=rng.lognormal(8,1,n).clip(100,100000); d['promised_wait_hours']=rng.gamma(2,13,n).clip(1,120); d['prior_cancel_fraction']=rng.beta(1.8,10,n); d['stock_availability']=rng.beta(8,2,n); d['distance_km']=rng.gamma(2,35,n).clip(1,400); d['order_hour']=d.order_time.dt.hour; d['customer_tenure_days']=rng.integers(1,1500,n); d['payment_confirmed']=rng.binomial(1,.79,n); d['channel']=rng.choice(['web','app','business'],n); d['payment_method']=rng.choice(['prepaid','cash_on_delivery','invoice'],n,p=[.55,.35,.1]); d['priority']=rng.choice(['standard','urgent'],n,p=[.8,.2]);
  z=-4.4+.029*d.promised_wait_hours+4*d.prior_cancel_fraction+2.5*(1-d.stock_availability)+1.3*(1-d.payment_confirmed)+.55*(d.payment_method=='cash_on_delivery')+.8*((d.priority=='urgent')&(d.promised_wait_hours>24))+.65*((d.stock_availability<.65)&(d.promised_wait_hours>36))+.3*np.log(d.order_value_inr/3000)-.0006*d.customer_tenure_days+.003*d.distance_km+.2*(name=='test'); d[Y]=rng.binomial(1,1/(1+np.exp(-z))); d['split']=name
  for c in ['stock_availability','prior_cancel_fraction','channel']:d.loc[rng.random(n)<.02,c]=np.nan
  d.to_csv(D/(name+'.csv'),index=False);frames.append(d)
 pd.concat(frames).to_csv(D/'operational_records.csv',index=False)
 desc=['Order value in INR','Quoted hours until dispatch','Prior cancellation fraction available at order entry','Stock availability fraction at order entry','Expected delivery distance km','Order hour (0–23)','Customer tenure in days','Payment confirmation at order entry (0/1)','Order intake channel','Payment method','Requested service priority']
 pd.DataFrame({'field':X+[Y,'order_id','order_time','split'],'role':['feature']*len(X)+['target','identifier','time','partition'],'description':desc+['Cancellation before dispatch','Fictional order identifier','Order entry timestamp','Chronological partition']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
 (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated order-entry records and Bernoulli cancellation outcomes with nonlinear interactions and final-period shift. Prior history and stock are simulated proxies, not observed commercial records. Independent order IDs; no linkage to earlier trips.','seed':SEED,'files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def inputs(d):
 a=d[X].copy()
 for c in N:a[c]=pd.to_numeric(a[c],errors='raise')
 if np.isinf(a[N]).any().any():raise ValueError('Infinite input')
 for c,lo,hi in zip(N,[0,0,0,0,0,0,0,0],[1000000,720,1,1,1000,23,36500,1]):
  if ((a[c]<lo)|(a[c]>hi)).any():raise ValueError('Invalid '+c)
 return a

def fit(d,params=None,baseline=False):
 pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),N),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),C)])
 model=LogisticRegression(max_iter=300) if baseline else LGBMClassifier(**params,n_jobs=2,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True)
 return make_pipeline(pre,model).fit(inputs(d),d[Y])
def predict(m,d):return m.predict_proba(inputs(d))[:,1]
def metrics(y,p,t):
 q=p>=t;return dict(accuracy=float(accuracy_score(y,q)),precision=float(precision_score(y,q,zero_division=0)),recall=float(recall_score(y,q,zero_division=0)),f1=float(f1_score(y,q,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p)),confusion=confusion_matrix(y,q,labels=[0,1]).tolist())
def threshold(y,p):return max([(float(t),float(f1_score(y,p>=t))) for t in np.arange(.1,.76,.025)],key=lambda x:x[1])[0]
def train(source):
 start=time.monotonic();a,b,c=[read(k) for k in ['train','validation','test']];rows=[]
 for leaves,trees,lr in [(15,80,.1),(31,100,.07),(15,150,.05)]:
  params=dict(num_leaves=leaves,n_estimators=trees,learning_rate=lr,min_child_samples=40);m=fit(a,params);rows.append({**params,'average_precision':float(average_precision_score(b[Y],predict(m,b)))})
 params={k:v for k,v in max(rows,key=lambda r:r['average_precision']).items() if k!='average_precision'};m=fit(a,params);vp=predict(m,b);t=threshold(b[Y],vp);p=predict(m,c);base=fit(a,baseline=True);bt=threshold(b[Y],predict(base,b));bp=predict(base,c);out=S/source;out.mkdir(parents=True,exist_ok=True);joblib.dump(m,out/'pipeline.joblib',compress=3);res=P/'RESULTS';prefix='' if source=='supplied' else 'local_';
 learning=[]
 for n in [1000,4000,8000,17500]:learning.append({'records':n,'average_precision':float(average_precision_score(b[Y],predict(fit(a.iloc[-n:],params),b)))})
 rng=np.random.default_rng(SEED);ap=average_precision_score(b[Y],vp);imp=[];ab=[]
 for f in X:
  z=b.copy();z[f]=rng.permutation(z[f]);imp.append({'feature':f,'validation_ap_drop':float(ap-average_precision_score(b[Y],predict(m,z)))})
  z=a.copy();w=b.copy();z[f]=np.nan if f in N else '__removed__';w[f]=z[f].iloc[0] if f in C else np.nan
  # Use a constant rather than all-NaN columns to keep preprocessing dimension stable.
  if f in N:z[f]=w[f]=0
  ab.append({'feature':f,'validation_ap_drop':float(ap-average_precision_score(b[Y],predict(fit(z,params),w)))})
 for k,records in [('tuning',rows),('learning',learning),('importance',imp),('ablation',ab),('thresholds',[{'threshold':float(q),'f1':float(f1_score(b[Y],vp>=q))} for q in np.arange(.1,.76,.025)])]:pd.DataFrame(records).to_csv(res/(prefix+k+'.csv'),index=False)
 c.assign(probability=p,predicted=(p>=t).astype(int),baseline_probability=bp).to_csv(res/(prefix+'predictions.csv'),index=False)
 meta=dict(model='LGBMClassifier',features=X,threshold=t,baseline_threshold=bt,params=params,test=metrics(c[Y],p,t),baseline=metrics(c[Y],bp,bt),runtime_seconds=time.monotonic()-start,python=platform.python_version(),lightgbm=lightgbm.__version__,model_sha256=digest(out/'pipeline.joblib'),dataset_manifest_sha256=digest(D/'manifest.json'),seed=SEED,preprocessing='Training-only median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features.')
 (out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
def load_model(source='supplied'):
 out=S/source;return joblib.load(out/'pipeline.joblib'),json.loads((out/'metadata.json').read_text())
def verify(source):
 m,meta=load_model(source); assert digest(S/source/'pipeline.joblib')==meta['model_sha256'];assert digest(D/'manifest.json')==meta['dataset_manifest_sha256'];assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items());d=read('test');r=metrics(d[Y],predict(m,d),meta['threshold']);assert all(np.allclose(r[k],v) for k,v in meta['test'].items());print(json.dumps(r,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='local');a=p.parse_args();{'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
