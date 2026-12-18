"""Estimate next-seven-day breakdown risk from pre-inspection fleet observations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse, hashlib, json, time, platform
import numpy as np,pandas as pd,joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix)
from sklearn.inspection import permutation_importance,partial_dependence
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=42
NUM=['age_years','odometer_km','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage','fault_count','weekly_km']; CAT=['vehicle_type']; X=NUM+CAT; Y='breakdown_next_7d'
DESC=['Vehicle age (years)','Odometer (km)','Days since last service','Recent engine temperature (C)','Recent vibration RMS (mm/s)','12V battery resting voltage (V)','Prior diagnostic fault count','Prior seven-day distance (km)','Vehicle class','Breakdown within following seven days (0/1)']
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    rng=np.random.default_rng(SEED); n=25000; groups=500; weeks=50
    ids=np.tile(np.arange(groups),weeks); week=np.repeat(np.arange(weeks),groups); age0=rng.uniform(.5,12,groups); odo0=age0*rng.uniform(13000,32000,groups); typ=rng.choice(['van','truck','light_truck'],groups,p=[.45,.3,.25]); usage=rng.uniform(300,1500,groups)
    age=age0[ids]+week/52; weekly=np.maximum(30,usage[ids]+rng.normal(0,180,n)); odo=odo0[ids]+week*usage[ids]; service=(week*7+rng.integers(0,100,groups)[ids])%120; temp=87+.035*service+.4*age+rng.normal(0,5,n); vib=1.5+.16*age+.012*service+rng.normal(0,.65,n); battery=12.7-.035*age-.003*service+rng.normal(0,.2,n); faults=rng.poisson(.2+.06*age+.008*service); latent=rng.normal(0,.35,groups)[ids]
    z=-2.6+.19*(age-6)+.016*(service-60)+.10*(temp-93)+.65*(vib-3)-1.4*(battery-12.2)+.34*faults+.00045*(weekly-900)+.25*(typ[ids]=='truck')+latent+.25*(week>=42)
    prob=1/(1+np.exp(-z)); y=rng.binomial(1,prob); df=pd.DataFrame(dict(vehicle_id=[f'VEH-{i:04d}' for i in ids],inspection_date=pd.Timestamp('2025-01-06')+pd.to_timedelta(week*7,unit='D'),age_years=age,odometer_km=odo,days_since_service=service,engine_temp_c=temp,vibration_mm_s=np.maximum(.1,vib),battery_voltage=battery,fault_count=faults,weekly_km=weekly,vehicle_type=typ[ids],breakdown_next_7d=y))
    for f in ['engine_temp_c','vibration_mm_s','battery_voltage']: df.loc[rng.random(n)<.025,f]=np.nan
    splits={'operational_records':df,'train':df.iloc[:17500],'validation':df.iloc[17500:21000],'test':df.iloc[21000:]}
    for name,data in splits.items(): data.to_csv(D/f'{name}.csv',index=False)
    pd.DataFrame({'variable':X+[Y],'definition':DESC,'role':['input']*len(X)+['target']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated weekly fleet inspection observations and Bernoulli breakdown outcomes; not actual maintenance records. 500 fictional vehicles over 50 weeks; vehicle attributes persist. Outcome generation uses latent vehicle effects and a final-period risk shift. Same fleet across chronological splits; no external or unseen-fleet validation. Vehicle IDs are not linked to earlier trip records.','seed':SEED,'files':{p.name:digest(p) for p in sorted(D.glob('*.csv'))}},indent=2))
def load(name): return pd.read_csv(D/f'{name}.csv')
def pipe(c,features=X):
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),[f for f in NUM if f in features]),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False,drop='first')),[f for f in CAT if f in features])]); return make_pipeline(pre,LogisticRegression(C=c,max_iter=300,random_state=SEED))
def metrics(y,p,t):
    k=p>=t; return {'accuracy':accuracy_score(y,k),'precision':precision_score(y,k,zero_division=0),'recall':recall_score(y,k,zero_division=0),'f1':f1_score(y,k,zero_division=0),'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p),'confusion_matrix':confusion_matrix(y,k,labels=[0,1]).tolist()}
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; out=P/'RESULTS'/source; out.mkdir(parents=True,exist_ok=True); dest=ROOT/'SAVED_MODELS'/'ML05'/source; dest.mkdir(parents=True,exist_ok=True)
    rows=[]; best=None
    for c in [.01,.1,1,10]:
        model=pipe(c).fit(tr[X],tr[Y]); p=model.predict_proba(va[X])[:,1]; score=brier_score_loss(va[Y],p); rows.append({'C':c,'validation_brier':score,'validation_auc':roc_auc_score(va[Y],p)})
        if best is None or score<best[0]: best=(score,c,model)
    score,c,model=best; pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False); vp=model.predict_proba(va[X])[:,1]; thresholds=np.arange(.1,.81,.025); ts=pd.DataFrame({'threshold':thresholds,'f1':[f1_score(va[Y],vp>=t) for t in thresholds]}); ts.to_csv(out/'thresholds.csv',index=False); threshold=float(ts.loc[ts.f1.idxmax(),'threshold'])
    learning=[]
    for n in [1000,4000,10000,17500]:
        s=tr.sample(n,random_state=SEED); m=pipe(c).fit(s[X],s[Y]); learning.append({'records':n,'train_brier':brier_score_loss(s[Y],m.predict_proba(s[X])[:,1]),'validation_brier':brier_score_loss(va[Y],m.predict_proba(va[X])[:,1])})
    pd.DataFrame(learning).to_csv(out/'learning_curve.csv',index=False)
    imp=permutation_importance(model,va[X],va[Y],scoring='average_precision',n_repeats=3,random_state=SEED,n_jobs=1); pd.DataFrame({'feature':X,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False).to_csv(out/'importance.csv',index=False)
    ab=[]
    for f in ['age_years','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage']:
        fs=[x for x in X if x!=f]; m=pipe(c,fs).fit(tr[fs],tr[Y]); ab.append({'removed':f,'validation_brier':brier_score_loss(va[Y],m.predict_proba(va[fs])[:,1])})
    pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
    pd.DataFrame({'feature':model[0].get_feature_names_out(),'coefficient':model[-1].coef_[0],'odds_ratio':np.exp(model[-1].coef_[0])}).to_csv(out/'coefficients.csv',index=False)
    pdp=partial_dependence(model,va[X].sample(400,random_state=SEED).astype({'days_since_service':float}),['days_since_service'],grid_resolution=15); pd.DataFrame({'days_since_service':pdp['grid_values'][0],'risk':pdp['average'][0]}).to_csv(out/'partial_dependence.csv',index=False)
    pred=model.predict_proba(te[X])[:,1]; base=np.repeat(tr[Y].mean(),len(te)); p=te[['vehicle_id','inspection_date',Y]].copy(); p['probability']=pred; p['baseline']=base; p.to_csv(out/'predictions.csv',index=False); joblib.dump(model,dest/'pipeline.joblib',compress=3)
    result={'model':'Logistic Regression','source':source,'selected_C':c,'validation_brier':score,'threshold':threshold,'test':metrics(te[Y],pred,threshold),'baseline':metrics(te[Y],base,.5),'records':[len(tr),len(va),len(te)],'prevalence':{k:float(d[Y].mean()) for k,d in zip(['train','validation','test'],[tr,va,te])},'seconds':time.monotonic()-start,'python':platform.python_version(),'sklearn':__import__('sklearn').__version__,'workers_limit':2,'artifact_sha256':digest(dest/'pipeline.joblib'),'dataset_manifest_sha256':digest(D/'manifest.json'),'artifact_bytes':(dest/'pipeline.joblib').stat().st_size,'features':X,'target':Y,'provenance':'Generated operational data; no commercial validation.'}
    for f in [out/'metrics.json',dest/'metadata.json']: f.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2)); return result
def verify(source):
    dest=ROOT/'SAVED_MODELS'/'ML05'/source; meta=json.loads((dest/'metadata.json').read_text()); assert digest(dest/'pipeline.joblib')==meta['artifact_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; mf=json.loads((D/'manifest.json').read_text()); assert all(digest(D/k)==v for k,v in mf['files'].items()); model=joblib.load(dest/'pipeline.joblib'); te=load('test'); p=model.predict_proba(te[X])[:,1]; ref=pd.read_csv(P/'RESULTS'/source/'predictions.csv'); assert np.allclose(p,ref.probability); assert np.isclose(metrics(te[Y],p,meta['threshold'])['brier'],meta['test']['brier']); print('ML05 verification passed'); return meta
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['generate','train','verify']); ap.add_argument('--source',choices=['supplied','local'],default='local'); a=ap.parse_args(); {'generate':lambda:generate(),'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
