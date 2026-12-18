import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.cluster import DBSCAN,KMeans
from sklearn.neighbors import BallTree
from sklearn.metrics import adjusted_rand_score,silhouette_score,precision_score,recall_score
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=47; R=6371.0088
X=['latitude','longitude']; CENTERS=np.array([[12.94,77.52],[12.99,77.70],[13.10,77.57],[12.83,77.65],[12.89,77.43],[13.07,77.77]])
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n): return pd.read_csv(D/f'{n}.csv')
def coords(d):
    a=np.asarray(d[X],float)
    if not np.isfinite(a).all() or (abs(a[:,0])>90).any() or (abs(a[:,1])>180).any(): raise ValueError('Invalid geographic coordinates')
    return np.radians(a)
def generate():
    rng=np.random.default_rng(SEED); frames=[]
    for name,n in [('train',3500),('validation',750),('test',750)]:
        labels=rng.choice(np.arange(-1,6),n,p=[.08,.16,.17,.13,.15,.15,.16]); a=CENTERS[labels.clip(0)].copy(); a+=rng.normal(0,[.010,.012],(n,2)); noise=labels==-1; a[noise]=rng.uniform([12.76,77.34],[13.18,77.86],(noise.sum(),2)); df=pd.DataFrame(a,columns=X); df['reference_zone']=labels; df['location_id']=[f'{name}-{i:05}' for i in range(n)]; df['split']=name; frames.append(df); df.to_csv(D/f'{name}.csv',index=False)
    pd.concat(frames).to_csv(D/'operational_records.csv',index=False)
    pd.DataFrame({'field':X+['reference_zone','location_id','split'],'role':['feature','feature','evaluation only','identifier','partition'],'description':['Latitude degrees','Longitude degrees','Generator reference zone; -1 background','Unique fictional stop','Independent draw partition']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated fictional delivery locations around six designed geographic centers in the Bengaluru area; no actual customer addresses. Background points may fall inside density regions. Independent draws from the same distribution, not geographic transfer validation.','seed':SEED,'files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def fit(d,eps,mins): return DBSCAN(eps=eps/R,min_samples=mins,metric='haversine',algorithm='ball_tree',n_jobs=2).fit(coords(d))
def assign(m,d):
    a=coords(d); out=np.full(len(a),-1,dtype=int)
    if len(m.components_):
        dist,idx=BallTree(m.components_,metric='haversine').query(a,k=1); ok=dist[:,0]<=m.eps; out[ok]=m.labels_[m.core_sample_indices_[idx[ok,0]]]
    return out
def metrics(d,p):
    y=d.reference_zone.to_numpy(); keep=p!=-1; groups=len(set(p)-{-1}); sil=None
    if groups>1 and keep.sum()>groups: sil=float(silhouette_score(coords(d)[keep],p[keep],metric='haversine',sample_size=min(700,int(keep.sum())),random_state=SEED))
    return {'ari':float(adjusted_rand_score(y,p)),'clusters':groups,'coverage':float(keep.mean()),'noise_precision':float(precision_score(y==-1,p==-1,zero_division=0)),'noise_recall':float(recall_score(y==-1,p==-1,zero_division=0)),'silhouette_nonnoise':sil}
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; rows=[]
    for e in (.35,.55,.75,1.0,1.3):
        for n in (5,10,20):
            m=fit(tr,e,n); rows.append({'eps_km':e,'min_samples':n,**metrics(va,assign(m,va))})
    feasible=[r for r in rows if r['clusters']>=2 and r['coverage']>=.80 and r['silhouette_nonnoise'] is not None]; best=max(feasible,key=lambda r:r['silhouette_nonnoise']); e,n=best['eps_km'],best['min_samples']; m=fit(tr,e,n); pred=assign(m,te); km=KMeans(n_clusters=6,n_init=10,random_state=SEED).fit(coords(tr)); base=metrics(te,km.predict(coords(te))); result=metrics(te,pred)
    learning=[]
    for size in (500,1000,2000,3500):
        sub=tr.sample(size,random_state=SEED); learning.append({'records':size,**metrics(va,assign(fit(sub,e,n),va))})
    out=ROOT/'SAVED_MODELS'/'ML07'/source; out.mkdir(parents=True,exist_ok=True); joblib.dump(m,out/'pipeline.joblib',compress=3)
    meta={'model':'DBSCAN','features':X,'eps_km':e,'min_samples':n,'test':result,'baseline_kmeans':base,'validation_selection':'maximize non-noise silhouette with >=80% coverage and >=2 clusters; reference labels not used for selection','runtime_seconds':time.monotonic()-start,'python':platform.python_version(),'sklearn':sklearn.__version__,'model_sha256':digest(out/'pipeline.joblib'),'dataset_manifest_sha256':digest(D/'manifest.json'),'assignment':'nearest training core within eps; otherwise -1; not incremental DBSCAN','seed':SEED}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); res=P/'RESULTS'; prefix='' if source=='supplied' else 'local_'; pd.DataFrame(rows).to_csv(res/f'{prefix}tuning.csv',index=False); pd.DataFrame(learning).to_csv(res/f'{prefix}learning.csv',index=False); te.assign(predicted_zone=pred).to_csv(res/f'{prefix}predictions.csv',index=False); print(json.dumps(meta,indent=2))
def verify(source):
    out=ROOT/'SAVED_MODELS'/'ML07'/source; meta=json.loads((out/'metadata.json').read_text()); assert digest(out/'pipeline.joblib')==meta['model_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; m=joblib.load(out/'pipeline.joblib'); result=metrics(load('test'),assign(m,load('test'))); assert result==meta['test']; print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','train','verify']); p.add_argument('--source',choices=['local','supplied'],default='local'); a=p.parse_args(); {'generate':lambda:generate(),'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
