"""Grouped LambdaMART route ranking on programmatically generated scenarios."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import ndcg_score
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; DATA=P/'DATASETS'; RESULTS=P/'RESULTS'
FEATURES=['distance_km','eta_min','cost_inr','traffic','reliability','toll_inr','priority','slack_min']
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
 r=np.random.default_rng(1901); rows=[]
 for q in range(2400):
  base=r.uniform(8,100); priority=int(r.integers(0,2)); slack=r.uniform(35,180)
  for j in range(5):
   dist=base*r.uniform(.85,1.45); traffic=r.uniform(.05,.95); eta=dist/r.uniform(35,65)*60*(1+.75*traffic); toll=r.choice([0,30,80,150]); cost=dist*12+toll; rel=r.uniform(.68,.99)
   utility=2.2*rel-.004*cost-.009*eta-1.1*priority*max(0,eta-slack)/60-.65*traffic+r.normal(0,.22)
   rows.append([q,j,dist,eta,cost,traffic,rel,toll,priority,slack,utility,'train' if q<1680 else 'validation' if q<2040 else 'test'])
 d=pd.DataFrame(rows,columns=['request_id','route_id']+FEATURES+['utility','split']); d['relevance']=d.groupby('request_id').utility.rank(method='first').astype(int)-1; d=d.drop(columns='utility'); d.to_csv(DATA/'routes.csv',index=False); dump(DATA/'manifest.json',{'provenance':'Programmatically generated route candidates; relevance from designed utility and random variation; no commercial route observations.','files':{'routes.csv':sha(DATA/'routes.csv')}})
def load():return pd.read_csv(DATA/'routes.csv')
def baseline(d):return 2*d.reliability-.004*d.cost_inr-.009*d.eta_min-.65*d.traffic

def evaluate(d,s):
 a=np.asarray(s).reshape(-1,5); y=d.relevance.to_numpy().reshape(-1,5); order=np.argsort(-a,axis=1,kind='stable'); ranked=np.take_along_axis(y,order,axis=1); gains=2**y-1; discount=1/np.log2(np.arange(2,5)); dcg=((2**ranked[:,:3]-1)*discount).sum(1); ideal=(np.sort(gains,axis=1)[:,::-1][:,:3]*discount).sum(1); return {'ndcg_at_3':float(np.mean(dcg/ideal)),'precision_at_2':float(np.mean((ranked[:,:2]>=3).sum(1)/2)),'recall_at_2':float(np.mean((ranked[:,:2]>=3).sum(1)/2)),'mrr':float(np.mean(1/(np.argmax(ranked==4,axis=1)+1))),'top1':float(np.mean(ranked[:,0]==4))}
def fit(d,leaves,trees):
 model=lgb.LGBMRanker(objective='lambdarank',n_estimators=trees,num_leaves=leaves,learning_rate=.07,min_child_samples=30,n_jobs=2,random_state=19,deterministic=True,force_col_wise=True,verbosity=-1); model.fit(d[FEATURES],d.relevance,group=d.groupby('request_id',sort=False).size().tolist()); return model

def train(source):
 start=time.perf_counter(); d=load(); tr=d[d.split=='train']; va=d[d.split=='validation']; te=d[d.split=='test']; trials=[]; best=None
 for leaves,trees in [(7,60),(15,100),(31,100)]:
  m=fit(tr,leaves,trees); v=evaluate(va,m.predict(va[FEATURES])); trials.append({'leaves':leaves,'trees':trees,**v});
  if best is None or v['ndcg_at_3']>best[0]:best=(v['ndcg_at_3'],m,leaves,trees)
 _,m,leaves,trees=best; scores=m.predict(te[FEATURES]); out=ROOT/'SAVED_MODELS'/'ML19'/source; out.mkdir(parents=True,exist_ok=True); m.booster_.save_model(str(out/'model.txt')); result={'selected':{'leaves':leaves,'trees':trees},'trials':trials,'test':evaluate(te,scores),'baseline':evaluate(te,baseline(te)),'seconds':time.perf_counter()-start,'artifact_sha256':sha(out/'model.txt'),'artifact_bytes':(out/'model.txt').stat().st_size,'feature_importance':dict(zip(FEATURES,map(int,m.feature_importances_)))}; dump(out/'metadata.json',result)
 if source=='supplied':dump(RESULTS/'metrics.json',result); te.assign(score=scores).to_csv(RESULTS/'test_predictions.csv',index=False)
 print(json.dumps(result,indent=2))
def verify(source):
 out=ROOT/'SAVED_MODELS'/'ML19'/source; meta=json.loads((out/'metadata.json').read_text()); assert sha(out/'model.txt')==meta['artifact_sha256']; d=load(); te=d[d.split=='test']; m=lgb.Booster(model_file=str(out/'model.txt')); actual=evaluate(te,m.predict(te[FEATURES],num_threads=2)); assert all(abs(actual[k]-v)<1e-10 for k,v in meta['test'].items()); print('PASS',actual)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='supplied');a=p.parse_args();generate() if a.action=='generate' else train(a.source) if a.action=='train' else verify(a.source)
