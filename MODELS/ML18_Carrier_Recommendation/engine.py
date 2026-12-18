"""Biased explicit-feedback matrix factorisation; CPU-only alternating ridge regression."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='2'
import numpy as np
import pandas as pd
import argparse,json,hashlib,time
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; DATA=P/'DATASETS'; RESULTS=P/'RESULTS'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def generate():
 r=np.random.default_rng(1801); ids=pd.read_csv(ROOT/'MODELS/ML08_Customer_Segmentation/DATASETS/train.csv').customer_id.iloc[:800].tolist(); U=r.normal(0,1,(800,3)); V=r.normal(0,1,(30,3)); cb=r.normal(0,.35,30); ub=r.normal(0,.25,800); rows=[]
 for u in range(800):
  for t,i in enumerate(r.choice(30,18,replace=False)):
   rating=np.clip(np.round(3.4+ub[u]+cb[i]+.65*(U[u]@V[i])/np.sqrt(3)+r.normal(0,.45)),1,5)
   rows.append((ids[u],u,f'CAR{i+1:02}',i,t+1,int(rating),'train' if t<12 else 'validation' if t<15 else 'test'))
 pd.DataFrame(rows,columns=['customer_id','user_index','carrier_id','carrier_index','interaction_order','rating','split']).to_csv(DATA/'ratings.csv',index=False)
 dump(DATA/'manifest.json',{'provenance':'Programmatically generated ratings with latent preference structure; ML08 customer identifiers reused; no actual carrier ratings.','files':{'ratings.csv':sha(DATA/'ratings.csv')}})
def load():return pd.read_csv(DATA/'ratings.csv')
def fit(tr,k,reg,epochs=12):
 u=tr.user_index.to_numpy(); i=tr.carrier_index.to_numpy(); y=tr.rating.to_numpy(); mu=float(y.mean()); rng=np.random.default_rng(18); A=rng.normal(0,.1,(800,k)); B=rng.normal(0,.1,(30,k)); bu=np.zeros(800); bi=np.zeros(30); ug=[np.flatnonzero(u==j) for j in range(800)]; ig=[np.flatnonzero(i==j) for j in range(30)]; eye=np.eye(k+1)*reg; losses=[]
 for ep in range(epochs):
  for j,idx in enumerate(ug):
   if len(idx):
    X=np.column_stack((np.ones(len(idx)),B[i[idx]])); z=np.linalg.solve(X.T@X+eye,X.T@(y[idx]-mu-bi[i[idx]]));bu[j]=z[0];A[j]=z[1:]
  for j,idx in enumerate(ig):
   if len(idx):
    X=np.column_stack((np.ones(len(idx)),A[u[idx]]));z=np.linalg.solve(X.T@X+eye,X.T@(y[idx]-mu-bu[u[idx]]));bi[j]=z[0];B[j]=z[1:]
  losses.append(float(np.sqrt(np.mean((y-mu-bu[u]-bi[i]-np.sum(A[u]*B[i],axis=1))**2))))
 return dict(mu=mu,bu=bu,bi=bi,A=A,B=B),losses
def scores(m):return np.clip(m['mu']+m['bu'][:,None]+m['bi'][None,:]+m['A']@m['B'].T,1,5)
def evaluate(s,d,k=2):
 y=d.rating.to_numpy(); p=s[d.user_index,d.carrier_index]; rank=[]
 for u,g in d.groupby('user_index'):
  rel=(g.rating.to_numpy()>=4).astype(int); order=np.argsort(-s[u,g.carrier_index.to_numpy()],kind='stable'); hits=rel[order[:k]].sum(); ideal=np.sort(rel)[::-1][:k]; weights=1/np.log2(np.arange(2,k+2)); dcg=float(rel[order[:k]]@weights); idcg=float(ideal@weights)
  if rel.sum():rank.append((hits/k,hits/rel.sum(),dcg/idcg))
 return dict(mae=float(np.mean(abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))),precision_at_2=float(np.mean(rank,axis=0)[0]),recall_at_2=float(np.mean(rank,axis=0)[1]),ndcg_at_2=float(np.mean(rank,axis=0)[2]),ranking_users=len(rank))
def train(source):
 start=time.perf_counter(); d=load();tr=d[d.split=='train'];va=d[d.split=='validation'];te=d[d.split=='test']; trials=[]; best=None
 for k,reg in [(2,.5),(4,.5),(6,.5),(4,2.)]:
  m,loss=fit(tr,k,reg); v=evaluate(scores(m),va);trials.append(dict(factors=k,regularisation=reg,**v));
  if best is None or v['rmse']<best[0]:best=(v['rmse'],k,reg,m,loss)
 _,k,reg,m,loss=best; baseline=np.tile(tr.groupby('carrier_index').rating.mean().reindex(range(30)).fillna(tr.rating.mean()).to_numpy(),(800,1)); dest=ROOT/'SAVED_MODELS'/'ML18'/source;dest.mkdir(parents=True,exist_ok=True);np.savez(dest/'model.npz',**m); result=dict(counts=d.split.value_counts().to_dict(),factors=k,regularisation=reg,epochs=12,trials=trials,learning=loss,test=evaluate(scores(m),te),baseline=evaluate(baseline,te),runtime_seconds=time.perf_counter()-start,artifact_bytes=(dest/'model.npz').stat().st_size);dump(RESULTS/f'{source}_metrics.json',result);dump(dest/'metadata.json',dict(dataset_hash=sha(DATA/'ratings.csv'),artifact_hash=sha(dest/'model.npz'),test=result['test']));print(json.dumps(result,indent=2));return result
def verify(source):
 dest=ROOT/'SAVED_MODELS'/'ML18'/source; meta=json.loads((dest/'metadata.json').read_text());assert sha(dest/'model.npz')==meta['artifact_hash'];assert sha(DATA/'ratings.csv')==meta['dataset_hash'];d=load();m=dict(np.load(dest/'model.npz',allow_pickle=False)); actual=evaluate(scores(m),d[d.split=='test']);assert all(np.isclose(actual[k],v) for k,v in meta['test'].items());print('ML18 verification PASS')
def recommend(customer_id,k=5,source='supplied'):
 d=load(); rows=d[d.customer_id==customer_id];
 if rows.empty or not 1<=k<=30:raise ValueError('Known customer and valid recommendation count required')
 u=int(rows.user_index.iloc[0]); seen=set(rows[rows.split=='train'].carrier_index);m=dict(np.load(ROOT/'SAVED_MODELS'/'ML18'/source/'model.npz',allow_pickle=False));s=scores(m)[u];return [(f'CAR{i+1:02}',float(s[i])) for i in np.argsort(-s,kind='stable') if i not in seen][:k]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='supplied');a=p.parse_args();{'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
