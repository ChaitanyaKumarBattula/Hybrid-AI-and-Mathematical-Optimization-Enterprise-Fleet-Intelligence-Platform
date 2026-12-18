import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.metrics import silhouette_score, davies_bouldin_score,calinski_harabasz_score,adjusted_rand_score
from sklearn.decomposition import PCA
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=48
X=['orders_90d','recency_days','mean_order_value_inr','mean_weight_kg','urgent_fraction','return_fraction']
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n): return pd.read_csv(D/f'{n}.csv')
def generate():
    rng=np.random.default_rng(SEED); frames=[]
    for name,n in [('train',10500),('validation',2250),('test',2250)]:
        group=rng.choice(4,n,p=[.32,.28,.25,.15]); latent=rng.normal(size=n)
        orders=np.maximum(1,rng.poisson(np.array([4,19,9,35])[group]*np.exp(.23*latent)))
        rec=np.clip(rng.gamma(2,np.array([12,3,7,1.7])[group]),0,89)
        val=np.exp(np.log(np.array([1800,4200,14000,9500])[group])+.45*rng.normal(size=n)+.13*latent)
        weight=np.exp(np.log(np.array([3,8,55,22])[group])+.43*rng.normal(size=n)+.10*latent)
        urgent=rng.binomial(orders,np.array([.08,.20,.09,.52])[group])/orders
        returns=rng.binomial(orders,np.array([.12,.05,.035,.09])[group])/orders
        df=pd.DataFrame(dict(zip(X,[orders,rec,val,weight,urgent,returns]))); df['reference_segment']=group; df['customer_id']=[f'C-{name}-{i:05}' for i in range(n)]; df['split']=name
        for c in X[1:]: df.loc[rng.random(n)<.012,c]=np.nan
        df.to_csv(D/f'{name}.csv',index=False); frames.append(df)
    pd.concat(frames).to_csv(D/'operational_records.csv',index=False)
    pd.DataFrame({'field':X+['reference_segment','customer_id','split'],'role':['feature']*6+['evaluation only','identifier','partition'],'description':['Orders in preceding 90 days','Days since last order','Mean order value INR','Mean shipment weight kg','Share urgent orders','Share returned orders','Generator reference profile, not a training label','Fictional unique customer','Independent customer partition']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated fictional customer summaries for a 90-day observation window. Four overlapping behavioural profiles, stochastic orders and missing values; no real customer transactions. Independent customer partitions from one distribution, not future-period validation. Not linked to earlier trip IDs.','seed':SEED,'files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def inputs(d):
    a=d[X].astype(float); v=a.to_numpy();
    if np.isinf(v).any() or (a<0).any().any() or (a[X[-2:]]>1).any().any(): raise ValueError('Invalid customer feature values')
    return a
# log1p applied to all nonnegative features; monotonic, compresses large values. fractions also transformed consistently.
def fit(d,k,seed=SEED,scale=True):
    return Pipeline([('impute',SimpleImputer(strategy='median')),('log',FunctionTransformer(np.log1p)),('scale',StandardScaler() if scale else 'passthrough'),('cluster',KMeans(n_clusters=k,n_init=10,random_state=seed,max_iter=200))]).fit(inputs(d))
def predict(m,d): return m.predict(inputs(d))
def metrics(m,d):
    z=m[:-1].transform(inputs(d)); p=predict(m,d); counts=np.bincount(p,minlength=m[-1].n_clusters)
    return {'silhouette':float(silhouette_score(z,p,sample_size=min(1000,len(z)),random_state=SEED)),'davies_bouldin':float(davies_bouldin_score(z,p)),'calinski_harabasz':float(calinski_harabasz_score(z,p)),'reference_ari':float(adjusted_rand_score(d.reference_segment,p)),'min_cluster_fraction':float(counts.min()/len(d)),'mean_squared_distance':float(np.min(m[-1].transform(z),axis=1).__pow__(2).mean())}
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; rows=[]
    for k in range(2,9):
        m=fit(tr,k); rows.append({'k':k,**metrics(m,va),'inertia':float(m[-1].inertia_)})
    best=max((r for r in rows if r['min_cluster_fraction']>=.05),key=lambda r:r['silhouette']); k=best['k']; m=fit(tr,k); result=metrics(m,te); pred=predict(m,te)
    baseline=fit(tr,k,scale=False); bp=predict(baseline,te); z=m[:-1].transform(inputs(te)); base={'silhouette_common_space':float(silhouette_score(z,bp,sample_size=1000,random_state=SEED)),'reference_ari':float(adjusted_rand_score(te.reference_segment,bp))}
    learning=[]
    for size in (1000,3000,6000,10500):
        mm=fit(tr.sample(size,random_state=SEED),k); learning.append({'records':size,**metrics(mm,va)})
    stability=[]; ref=predict(m,va)
    for seed in (49,50,51,52,53):
        mm=fit(tr.sample(frac=.8,random_state=seed),k,seed); stability.append({'seed':seed,'validation_ari':float(adjusted_rand_score(ref,predict(mm,va)))})
    out=ROOT/'SAVED_MODELS'/'ML08'/source; out.mkdir(parents=True,exist_ok=True); joblib.dump(m,out/'pipeline.joblib',compress=3)
    meta={'model':'KMeans','features':X,'k':k,'test':result,'baseline_unscaled':base,'validation_selection':'maximum validation silhouette subject to >=5% smallest cluster; reference labels not used','runtime_seconds':time.monotonic()-start,'python':platform.python_version(),'sklearn':sklearn.__version__,'model_sha256':digest(out/'pipeline.joblib'),'dataset_manifest_sha256':digest(D/'manifest.json'),'seed':SEED,'stability_mean_ari':float(np.mean([x['validation_ari'] for x in stability]))}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); res=P/'RESULTS'; pre='' if source=='supplied' else 'local_';
    for n,r in [('tuning',rows),('learning',learning),('stability',stability)]: pd.DataFrame(r).to_csv(res/f'{pre}{n}.csv',index=False)
    te.assign(cluster=pred).to_csv(res/f'{pre}predictions.csv',index=False); te.assign(cluster=pred).groupby('cluster')[X].median().to_csv(res/f'{pre}profiles.csv'); print(json.dumps(meta,indent=2))
def verify(source):
    out=ROOT/'SAVED_MODELS'/'ML08'/source; meta=json.loads((out/'metadata.json').read_text()); assert digest(out/'pipeline.joblib')==meta['model_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items()); m=joblib.load(out/'pipeline.joblib'); result=metrics(m,load('test')); assert all(np.isclose(result[k],v,rtol=1e-6) for k,v in meta['test'].items()); print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','train','verify']); p.add_argument('--source',choices=['local','supplied'],default='local'); a=p.parse_args(); {'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
