"""Train-only scaled PCA compression of fleet telemetry; observed-entry reconstruction evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
P=Path(__file__).resolve().parent;ROOT=P.parents[1];DATA=P/'DATASETS';RESULTS=P/'RESULTS'
FEATURES=['engine_temp_c','vibration_mm_s','battery_voltage','brake_events_per_100km','idle_fraction','rpm_variation','fuel_rate_lph']
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
 src=ROOT/'MODELS/ML06_Abnormal_Vehicle_Behaviour/DATASETS';parts=[]
 for split in ['train','validation','test']:
  d=pd.read_csv(src/(split+'.csv'));d=d[['vehicle_id','inspection_date',*FEATURES]].copy();d['split']=split;parts.append(d)
 pd.concat(parts,ignore_index=True).to_csv(DATA/'telemetry.csv',index=False);dump(DATA/'manifest.json',{'provenance':'Derived without new measurements from ML06 programmatically generated operational telemetry; same chronological splits and vehicle identifiers. Event labels excluded.','files':{'telemetry.csv':sha(DATA/'telemetry.csv')}})
def load():return pd.read_csv(DATA/'telemetry.csv')
def fit(d):
 x=d[FEATURES].to_numpy(float);imp=SimpleImputer(strategy='median').fit(x);filled=imp.transform(x);sc=StandardScaler().fit(filled);z=sc.transform(filled);pca=PCA(svd_solver='full').fit(z)
 return {'median':imp.statistics_.tolist(),'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'pca_mean':pca.mean_.tolist(),'components':pca.components_.tolist(),'variance_ratio':pca.explained_variance_ratio_.tolist()}
def standardized(m,x):
 x=np.atleast_2d(np.asarray(x,float));
 if x.shape[1]!=len(FEATURES) or np.isinf(x).any():raise ValueError('Expected seven finite or missing telemetry features')
 return (np.where(np.isnan(x),m['median'],x)-m['mean'])/m['scale']
def encode(m,x,k=None):
 k=m['k'] if k is None else k
 if not 1<=k<=len(FEATURES):raise ValueError('Invalid component count')
 return (standardized(m,x)-m['pca_mean'])@np.array(m['components'])[:k].T
def decode(m,z):
 z=np.atleast_2d(np.asarray(z,float));k=z.shape[1]
 if not 1<=k<=len(FEATURES) or not np.isfinite(z).all():raise ValueError('Invalid compressed coordinates')
 return (z@np.array(m['components'])[:k]+m['pca_mean'])*m['scale']+m['mean']
def evaluate(m,x,k,baseline=False):
 x=np.asarray(x,float);z=standardized(m,x);valid=~np.isnan(x)
 if baseline:
  # Keep the k original channels most correlated with the others (train-only), fill others with training mean.
  ix=m['baseline_order'][:k];r=np.zeros_like(z);r[:,ix]=z[:,ix]
 else:r=(decode(m,encode(m,x,k))-m['mean'])/m['scale']
 err=(z-r)[valid];den=np.sum(z[valid]**2);return {'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(abs(err))),'retained_energy':float(1-np.sum(err**2)/den)}
def train(source):
 start=time.perf_counter();d=load();tr=d.query('split=="train"');va=d.query('split=="validation"');te=d.query('split=="test"');m=fit(tr);x=tr[FEATURES].to_numpy();corr=np.abs(np.corrcoef(standardized(m,x),rowvar=False));m['baseline_order']=np.argsort(-corr.sum(1)).tolist();trials=[]
 for k in range(1,8):trials.append({'k':k,'train_variance':float(sum(m['variance_ratio'][:k])),**evaluate(m,va[FEATURES],k)})
 # Select smallest representation with >=80% validation energy, capped at full dimension.
 k=next((t['k'] for t in trials if t['retained_energy']>=.8),7);m['k']=k;out=ROOT/'SAVED_MODELS/ML21'/source;out.mkdir(parents=True,exist_ok=True);dump(out/'model.json',m);a=te[FEATURES].to_numpy();recon=decode(m,encode(m,a));err=(a-recon)/np.array(m['scale']);missing=a.copy();rng=np.random.default_rng(21);mask=rng.random(a.shape)<.1;missing[mask]=np.nan;pred=decode(m,encode(m,missing));observed=np.isfinite(a)&mask
 learning=[]
 for n in [500,2000,6000,14000]:
  mm=fit(tr.iloc[:n]);learning.append({'n':n,**evaluate(mm,va[FEATURES],k)})
 result={'k':k,'trials':trials,'test':evaluate(m,a,k),'baseline':evaluate(m,a,k,True),'compression_fraction':1-k/7,'per_feature_rmse':dict(zip(FEATURES,np.sqrt(np.nanmean(err**2,axis=0)).tolist())),'masked_entry_rmse':float(np.sqrt(np.mean(((a-pred)/m['scale'])[observed]**2))),'learning':learning,'seconds':time.perf_counter()-start,'artifact_bytes':(out/'model.json').stat().st_size,'artifact_sha256':sha(out/'model.json')};dump(out/'metadata.json',result)
 if source=='supplied':
  dump(RESULTS/'metrics.json',result);pd.DataFrame(encode(m,a),columns=[f'PC{i+1}' for i in range(k)]).assign(vehicle_id=te.vehicle_id.to_numpy(),inspection_date=te.inspection_date.to_numpy()).to_csv(RESULTS/'test_compressed.csv',index=False)
 else:dump(RESULTS/'local_metrics.json',result)
 print(json.dumps(result,indent=2))
def verify(source):
 out=ROOT/'SAVED_MODELS/ML21'/source;m=json.loads((out/'model.json').read_text());meta=json.loads((out/'metadata.json').read_text());assert sha(out/'model.json')==meta['artifact_sha256'];actual=evaluate(m,load().query('split=="test"')[FEATURES],m['k']);assert all(abs(actual[k]-v)<1e-9 for k,v in meta['test'].items());print('PASS',actual)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='supplied');a=p.parse_args();generate() if a.action=='generate' else train(a.source) if a.action=='train' else verify(a.source)
