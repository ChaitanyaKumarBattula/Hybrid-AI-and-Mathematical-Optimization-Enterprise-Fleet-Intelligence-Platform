import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,catboost
from catboost import CatBoostClassifier,Pool
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,log_loss
from sklearn.inspection import permutation_importance
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=49
X=['distance_km','traffic_index','departure_hour','weather','road_type','vehicle_type','prior_failed_fraction','address_quality','appointment_confirmed','delivery_channel','parcel_weight_kg']
CAT=['weather','road_type','vehicle_type','delivery_channel']; Y='first_attempt_failed'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n): return pd.read_csv(D/f'{n}.csv')
def generate():
    rng=np.random.default_rng(SEED); frames=[]
    for name in ('train','validation','test'):
        src=pd.read_csv(ROOT/'MODELS/ML02_Late_Delivery_Risk/DATASETS'/f'{name}.csv'); n=len(src)
        d=src[['trip_id','departure_time']+X[:6]].copy(); d['prior_failed_fraction']=rng.beta(2,12,n); d['address_quality']=rng.beta(7,2,n); d['appointment_confirmed']=rng.binomial(1,.72,n); d['delivery_channel']=rng.choice(['residential','business','locker'],n,p=[.62,.28,.10]); d['parcel_weight_kg']=rng.lognormal(1.4,.85,n).clip(.1,70)
        z=-3.3+4*d.prior_failed_fraction+3*(1-d.address_quality)+1.0*(1-d.appointment_confirmed)+.8*(d.delivery_channel=='residential')-1.2*(d.delivery_channel=='locker')+.9*d.traffic_index.fillna(.5)+.7*((d.departure_hour>=17)&(d.delivery_channel=='business'))+1.2*((d.address_quality<.5)&(d.appointment_confirmed==0))+.25*np.log1p(d.parcel_weight_kg)+.18*(name=='test')
        d[Y]=rng.binomial(1,1/(1+np.exp(-z))); d['split']=name
        for c in ['address_quality','prior_failed_fraction','weather']: d.loc[rng.random(n)<.015,c]=np.nan
        d.to_csv(D/f'{name}.csv',index=False); frames.append(d)
    pd.concat(frames).to_csv(D/'operational_records.csv',index=False)
    desc=['Trip distance km','Pre-dispatch congestion index','Departure hour 0–23','Forecast weather category','Road category','Vehicle category','Historical failure fraction available before dispatch','Address completeness score 0–1','Appointment confirmed before dispatch 0/1','Delivery destination channel','Parcel weight kg']
    pd.DataFrame({'field':X+[Y,'trip_id','departure_time','split'],'role':['feature']*len(X)+['target','identifier','time','partition'],'description':desc+['Failed first delivery attempt, regardless of lateness','Linked ML02 trip identifier','Chronological departure','Partition']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated operational simulation outcomes and customer/address attributes linked to ML02 trip IDs. Stochastic Bernoulli outcomes with nonlinear interactions and a modest final-period shift. Historical failure fraction is a generated pre-dispatch proxy, not measured customer history. No commercial delivery records.','seed':SEED,'files':{p.name:digest(p) for p in D.glob('*.csv')}},indent=2))
def inputs(d):
    a=d[X].copy()
    for c in CAT: a[c]=a[c].fillna('__MISSING__').astype(str)
    for c in set(X)-set(CAT): a[c]=pd.to_numeric(a[c],errors='raise')
    if np.isinf(a.select_dtypes('number')).any().any(): raise ValueError('Infinite input')
    for c,lo,hi in [('distance_km',0,1000),('traffic_index',0,1),('departure_hour',0,23),('prior_failed_fraction',0,1),('address_quality',0,1),('appointment_confirmed',0,1),('parcel_weight_kg',0,1000)]:
        if ((a[c]<lo)|(a[c]>hi)).any(): raise ValueError('Invalid '+c)
    return a
def fit(d,depth=5,iterations=100,learning_rate=.1):
    return CatBoostClassifier(depth=depth,iterations=iterations,learning_rate=learning_rate,random_seed=SEED,thread_count=2,verbose=False,allow_writing_files=False,cat_features=CAT).fit(inputs(d),d[Y])
def predict(m,d): return m.predict_proba(inputs(d),thread_count=2)[:,1]
def metrics(y,p,t):
    q=p>=t; return dict(accuracy=float(accuracy_score(y,q)),precision=float(precision_score(y,q,zero_division=0)),recall=float(recall_score(y,q,zero_division=0)),f1=float(f1_score(y,q,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p)),confusion=confusion_matrix(y,q,labels=[0,1]).tolist())
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; rows=[]
    for dep,it,lr in [(4,80,.1),(5,120,.08),(6,120,.08)]:
        m=fit(tr,dep,it,lr); p=predict(m,va); rows.append(dict(depth=dep,iterations=it,learning_rate=lr,average_precision=average_precision_score(va[Y],p)))
    best=max(rows,key=lambda r:r['average_precision']); params={k:best[k] for k in ('depth','iterations','learning_rate')}; m=fit(tr,**params); vp=predict(m,va); thresholds=[dict(threshold=float(t),f1=float(f1_score(va[Y],vp>=t))) for t in np.arange(.15,.71,.025)]; t=max(thresholds,key=lambda r:r['f1'])['threshold']; p=predict(m,te); result=metrics(te[Y],p,t); base=metrics(te[Y],np.full(len(te),tr[Y].mean()),.5)
    learning=[]
    for n in (1000,3000,7000,14000):
        mm=fit(tr.iloc[-n:],**params); learning.append(dict(records=n,average_precision=average_precision_score(va[Y],predict(mm,va))))
    out=ROOT/'SAVED_MODELS'/'ML09'/source; out.mkdir(parents=True,exist_ok=True); m.save_model(str(out/'model.cbm')); res=P/'RESULTS'; pre='' if source=='supplied' else 'local_'
    for name,records in [('tuning',rows),('thresholds',thresholds),('learning',learning)]: pd.DataFrame(records).to_csv(res/f'{pre}{name}.csv',index=False)
    te.assign(probability=p,predicted=(p>=t).astype(int)).to_csv(res/f'{pre}predictions.csv',index=False)
    # Permutation on validation only; no model selection on test.
    rng=np.random.default_rng(SEED); imp=[]
    ap=average_precision_score(va[Y],vp)
    for c in X:
        a=va.copy(); a[c]=rng.permutation(a[c]); imp.append({'feature':c,'validation_ap_drop':float(ap-average_precision_score(va[Y],predict(m,a)))})
    pd.DataFrame(imp).to_csv(res/f'{pre}importance.csv',index=False)
    meta={'model':'CatBoostClassifier','features':X,'categorical':CAT,'threshold':t,'params':params,'test':result,'baseline':base,'training_prevalence':float(tr[Y].mean()),'runtime_seconds':time.monotonic()-start,'python':platform.python_version(),'catboost':catboost.__version__,'model_sha256':digest(out/'model.cbm'),'dataset_manifest_sha256':digest(D/'manifest.json'),'seed':SEED,'preprocessing':'Numeric NaN handled natively; categorical NaN mapped to __MISSING__; no scaling.'}; (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
def load_model(source):
    out=ROOT/'SAVED_MODELS'/'ML09'/source; m=CatBoostClassifier(); m.load_model(str(out/'model.cbm')); return m,json.loads((out/'metadata.json').read_text())
def verify(source):
    m,meta=load_model(source); out=ROOT/'SAVED_MODELS'/'ML09'/source; assert digest(out/'model.cbm')==meta['model_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items()); te=load('test'); r=metrics(te[Y],predict(m,te),meta['threshold']); assert all(np.allclose(r[k],v) for k,v in meta['test'].items()); print(json.dumps(r,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','train','verify']); p.add_argument('--source',choices=['local','supplied'],default='local'); a=p.parse_args(); {'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
