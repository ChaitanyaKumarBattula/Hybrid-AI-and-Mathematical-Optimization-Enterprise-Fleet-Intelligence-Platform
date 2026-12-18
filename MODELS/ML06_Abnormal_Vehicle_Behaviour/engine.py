"""Unusual telemetry detection; alerts require investigation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,fbeta_score,confusion_matrix
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=46
X=['engine_temp_c','vibration_mm_s','battery_voltage','brake_events_per_100km','idle_fraction','rpm_variation','fuel_rate_lph']; Y='injected_event'
DESC=['Engine temperature (C)','Vibration RMS (mm/s)','Resting battery voltage (V)','Hard braking events per 100 km','Idle time fraction','Engine RPM standard deviation','Fuel rate (litres/hour)']
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n): return pd.read_csv(D/f'{n}.csv')
def generate():
    rng=np.random.default_rng(SEED); base=pd.read_csv(D/'fleet_reference.csv'); n=len(base); age=base.age_years.to_numpy(); truck=(base.vehicle_type=='truck').to_numpy(); usage=base.weekly_km.to_numpy(); latent=rng.normal(0,1,n)
    df=base[['vehicle_id','inspection_date']+X[:3]].copy(); df['brake_events_per_100km']=np.maximum(0,3+.8*latent+rng.normal(0,1.2,n)); df['idle_fraction']=np.clip(.17+.04*latent+rng.normal(0,.055,n),0,1); df['rpm_variation']=np.maximum(20,140+25*latent+12*truck+rng.normal(0,25,n)); df['fuel_rate_lph']=np.maximum(.5,5+3*truck+.1*age+.003*usage+latent+rng.normal(0,1,n))
    y=rng.random(n)<np.where(np.arange(n)>=17000,.10,.065); kind=rng.choice(['thermal','mechanical','electrical','driving','idle'],n); severity=rng.uniform(.55,1.5,n)
    for k,changes in {'thermal':{'engine_temp_c':25,'fuel_rate_lph':3},'mechanical':{'vibration_mm_s':5,'rpm_variation':100},'electrical':{'battery_voltage':-1.6},'driving':{'brake_events_per_100km':9,'rpm_variation':150},'idle':{'idle_fraction':.45,'fuel_rate_lph':5}}.items():
        mask=y&(kind==k)
        for f,delta in changes.items(): df.loc[mask,f]+=delta*severity[mask]
    df['idle_fraction']=df.idle_fraction.clip(0,1); df[Y]=y.astype(int); df['event_type']=np.where(y,kind,'none')
    for f in X: df.loc[rng.random(n)<.015,f]=np.nan
    for name,d in [('operational_records',df),('train',df.iloc[:14000]),('validation',df.iloc[14000:17000]),('test',df.iloc[17000:])]: d.to_csv(D/f'{name}.csv',index=False)
    pd.DataFrame({'variable':X+[Y,'event_type','vehicle_id','inspection_date'],'definition':DESC+['Injected abnormal event flag','Injected event category','Fleet identifier','Observation date'],'role':['input']*7+['evaluation','evaluation','identifier','time']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated telemetry linked to first 40 weeks of ML05 fictional fleet records. Controlled abnormal events injected with varying severity; labels excluded from fitting. Not measured telemetry. Same fleet across chronological splits.','seed':SEED,'files':{p.name:digest(p) for p in sorted(D.glob('*.csv'))}},indent=2))
def pipe(trees,samples,features=X): return make_pipeline(SimpleImputer(strategy='median'),IsolationForest(n_estimators=trees,max_samples=samples,contamination='auto',random_state=SEED,n_jobs=2))
def scores(m,d,features=X): return -m.score_samples(d[features])
def metrics(y,s,t):
    p=s>=t; cm=confusion_matrix(y,p,labels=[0,1]); return {'roc_auc':roc_auc_score(y,s),'average_precision':average_precision_score(y,s),'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),'f1':f1_score(y,p,zero_division=0),'f2':fbeta_score(y,p,beta=2,zero_division=0),'false_alarm_rate':float(cm[0,1]/cm[0].sum()),'confusion_matrix':cm.tolist()}
def threshold(y,s):
    ts=np.quantile(s,np.linspace(.75,.99,49)); return pd.DataFrame({'threshold':ts,'f2':[fbeta_score(y,s>=t,beta=2,zero_division=0) for t in ts]})
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; out=P/'RESULTS'/source; out.mkdir(parents=True,exist_ok=True); dest=ROOT/'SAVED_MODELS'/'ML06'/source; dest.mkdir(parents=True,exist_ok=True)
    rows=[]; best=None
    for trees,samples in [(60,128),(80,256),(100,512)]:
        m=pipe(trees,samples).fit(tr[X]); s=scores(m,va); ap=average_precision_score(va[Y],s); rows.append(dict(trees=trees,max_samples=samples,validation_ap=ap))
        if best is None or ap>best[0]: best=(ap,trees,samples,m)
    ap,trees,samples,m=best; pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False); vs=scores(m,va); ts=threshold(va[Y],vs); ts.to_csv(out/'thresholds.csv',index=False); t=float(ts.loc[ts.f2.idxmax(),'threshold'])
    lc=[]
    for n in [1000,4000,8000,14000]:
        sub=tr.sample(n,random_state=SEED); q=pipe(trees,samples).fit(sub[X]); lc.append({'records':n,'train_ap':average_precision_score(sub[Y],scores(q,sub)),'validation_ap':average_precision_score(va[Y],scores(q,va))})
    pd.DataFrame(lc).to_csv(out/'learning_curve.csv',index=False)
    rng=np.random.default_rng(SEED); imp=[]; ab=[]
    for f in X:
        vals=[]
        for _ in range(3):
            v=va.copy(); v[f]=rng.permutation(v[f]); vals.append(ap-average_precision_score(va[Y],scores(m,v)))
        imp.append({'feature':f,'importance':np.mean(vals),'std':np.std(vals)}); fs=[x for x in X if x!=f]; q=pipe(trees,samples).fit(tr[fs]); ab.append({'removed':f,'validation_ap':average_precision_score(va[Y],scores(q,va,fs))})
    pd.DataFrame(imp).to_csv(out/'importance.csv',index=False); pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
    med=tr[X].median(); mad=(tr[X]-med).abs().median().clip(lower=1e-6); z=lambda d: ((d[X].fillna(med)-med).abs()/mad).max(axis=1).to_numpy(); bvs=z(va); bts=threshold(va[Y],bvs); bt=float(bts.loc[bts.f2.idxmax(),'threshold']); s=scores(m,te); bs=z(te); pred=te[['vehicle_id','inspection_date',Y,'event_type']].copy(); pred['score']=s; pred['baseline_score']=bs; pred['alert']=(s>=t).astype(int); pred.to_csv(out/'predictions.csv',index=False)
    pred.groupby('event_type').agg(records=(Y,'size'),alert_rate=('alert','mean'),mean_score=('score','mean')).to_csv(out/'event_breakdown.csv'); joblib.dump(m,dest/'pipeline.joblib',compress=3)
    meta={'model':'Isolation Forest','source':source,'features':X,'target':Y,'threshold':t,'baseline_threshold':bt,'selected_trees':trees,'max_samples':samples,'validation_ap':ap,'test':metrics(te[Y],s,t),'baseline':metrics(te[Y],bs,bt),'records':[len(tr),len(va),len(te)],'prevalence':[float(d[Y].mean()) for d in (tr,va,te)],'seconds':time.monotonic()-start,'artifact_sha256':digest(dest/'pipeline.joblib'),'artifact_bytes':(dest/'pipeline.joblib').stat().st_size,'dataset_manifest_sha256':digest(D/'manifest.json'),'python':platform.python_version(),'sklearn':__import__('sklearn').__version__,'workers_limit':2,'provenance':'Generated telemetry; no real fleet validation. Labels used only for validation selection and evaluation; scores are not probabilities.'}
    for f in [out/'metrics.json',dest/'metadata.json']: f.write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2)); return meta
def verify(source):
    dest=ROOT/'SAVED_MODELS'/'ML06'/source; meta=json.loads((dest/'metadata.json').read_text()); assert digest(dest/'pipeline.joblib')==meta['artifact_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items()); m=joblib.load(dest/'pipeline.joblib'); te=load('test'); s=scores(m,te); ref=pd.read_csv(P/'RESULTS'/source/'predictions.csv'); assert np.allclose(s,ref.score); assert np.isclose(metrics(te[Y],s,meta['threshold'])['average_precision'],meta['test']['average_precision']); print('ML06 verification passed'); return meta
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['generate','train','verify']); p.add_argument('--source',choices=['supplied','local'],default='local'); a=p.parse_args(); {'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
