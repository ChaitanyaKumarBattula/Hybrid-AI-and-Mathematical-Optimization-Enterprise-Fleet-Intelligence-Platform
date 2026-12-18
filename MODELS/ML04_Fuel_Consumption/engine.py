"""Fuel consumption estimation from dispatch-time features; generated operational records."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import argparse,hashlib,json,time,platform
import numpy as np,pandas as pd,joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance,partial_dependence
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; SEED=42
NUM=['distance_km','traffic_index','historical_speed_kph','departure_hour','load_fraction','vehicle_age_years','gradient_pct']; CAT=['vehicle_type','weather','road_type']; X=NUM+CAT; Y='fuel_litres'
DESC=['Planned network distance (km)','Expected congestion index 0–1','Historical road speed (km/h), not actual trip speed','Departure hour 0–23','Planned load/capacity ratio','Vehicle age in years','Mean absolute road gradient (%)','Vehicle class','Expected weather','Road class','Generated trip fuel consumed (litres)']
BASE={'truck':.27,'van':.115,'light_truck':.18,'bike':.035,'car':.085}
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    src=ROOT/'MODELS'/'ML01_Travel_Time_Prediction'/'DATASETS'/'operational_records.csv'; df=pd.read_csv(src).sort_values(['departure_time','trip_id']).reset_index(drop=True); rng=np.random.default_rng(SEED); n=len(df)
    df['vehicle_age_years']=rng.integers(1,13,n); df['gradient_pct']=rng.gamma(2,.8,n).clip(0,9); base=df.vehicle_type.map(BASE); assert base.notna().all(),df.vehicle_type.unique()
    speed=df.historical_speed_kph; road=df.road_type.map({'urban':1.15,'rural':1.02,'highway':1.0}).fillna(1.05); rain=df.weather.fillna('clear').ne('clear')*.07
    expected=df.distance_km*base*road*(1+.28*df.load_fraction.fillna(.5)+.32*df.traffic_index.fillna(.4)+.022*df.vehicle_age_years+.045*df.gradient_pct+rain+.00015*(speed-65)**2)+.25*df.traffic_index.fillna(.4)
    df[Y]=np.maximum(.05,expected+rng.normal(0,.06*expected+.15,n)); df=df[['trip_id','departure_time']+X+[Y]]
    D.mkdir(exist_ok=True); splits={'operational_records':df,'train':df.iloc[:14000],'validation':df.iloc[14000:17000],'test':df.iloc[17000:]}
    for name,data in splits.items(): data.to_csv(D/f'{name}.csv',index=False)
    pd.DataFrame({'variable':X+[Y],'definition':DESC,'role':['input']*len(X)+['target']}).to_csv(D/'DATA_DICTIONARY.csv',index=False)
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated fuel outcomes using ML01 trip identifiers, explicit fuel-rate assumptions and seeded random noise; not commercial observations. Vehicle age and gradient are generated covariates. Missing source load/traffic/weather use fixed 0.5/0.4/clear assumptions only for outcome generation; missing predictors remain and are imputed using training data.','source_sha256':digest(src),'seed':SEED,'files':{p.name:digest(p) for p in sorted(D.glob('*.csv'))}},indent=2))
def load(name): return pd.read_csv(D/f'{name}.csv')
def pipe(params,features=X):
    pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),[x for x in NUM if x in features]),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),[x for x in CAT if x in features])]); return TransformedTargetRegressor(regressor=make_pipeline(pre,GradientBoostingRegressor(random_state=SEED,**params)),func=np.log,inverse_func=np.exp)
def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),'bias_pred_minus_actual':float(np.mean(p-y)),'p90_absolute_error':float(np.quantile(abs(p-y),.9))}
def baseline(d): return d.distance_km*d.vehicle_type.map(BASE)
def train(source):
    start=time.monotonic(); tr,va,te=[load(n) for n in ('train','validation','test')]; out=P/'RESULTS'/source; out.mkdir(parents=True,exist_ok=True); dest=ROOT/'SAVED_MODELS'/'ML04'/source; dest.mkdir(parents=True,exist_ok=True)
    configs=[dict(n_estimators=n,max_depth=d,learning_rate=l,min_samples_leaf=15) for n,d,l in [(35,2,.15),(50,3,.15),(60,3,.12)]]; rows=[]; best=None
    with threadpool_limits(2):
        for cfg in configs:
            model=pipe(cfg).fit(tr[X],tr[Y]); score=metrics(va[Y],model.predict(va[X]))['mae']; rows.append({**cfg,'validation_mae':score});
            if best is None or score<best[0]: best=(score,cfg,model)
        score,cfg,model=best; pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False)
        learning=[]
        for n in (1000,3000,7000,14000):
            s=tr.sample(n,random_state=SEED); m=pipe(cfg).fit(s[X],s[Y]); learning.append({'records':n,'train_mae':metrics(s[Y],m.predict(s[X]))['mae'],'validation_mae':metrics(va[Y],m.predict(va[X]))['mae']})
        pd.DataFrame(learning).to_csv(out/'learning_curve.csv',index=False)
        imp=permutation_importance(model,va[X],va[Y],scoring='neg_mean_absolute_error',n_repeats=2,random_state=SEED,n_jobs=1); pd.DataFrame({'feature':X,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False).to_csv(out/'importance.csv',index=False)
        ab=[]
        for f in ('distance_km','load_fraction','traffic_index','vehicle_type'):
            fs=[x for x in X if x!=f]; m=pipe(cfg,fs).fit(tr[fs],tr[Y]); ab.append({'removed':f,'validation_mae':metrics(va[Y],m.predict(va[fs]))['mae']})
        pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
        pdp=partial_dependence(model,va[X].sample(300,random_state=SEED),['load_fraction'],grid_resolution=15,method='brute'); pd.DataFrame({'load_fraction':pdp['grid_values'][0],'predicted_litres':pdp['average'][0]}).to_csv(out/'partial_dependence.csv',index=False)
        pred=model.predict(te[X]); predictions=te[['trip_id','vehicle_type',Y]].copy(); predictions['prediction']=pred; predictions['baseline']=baseline(te); predictions.to_csv(out/'predictions.csv',index=False)
        joblib.dump(model,dest/'pipeline.joblib',compress=3)
    result={'model':'Gradient Boosting Regressor','source':source,'selected':cfg,'validation_mae':score,'test':metrics(te[Y],pred),'baseline':metrics(te[Y],baseline(te)),'records':[len(tr),len(va),len(te)],'seconds':time.monotonic()-start,'python':platform.python_version(),'sklearn':__import__('sklearn').__version__,'workers_limit':2,'artifact_sha256':digest(dest/'pipeline.joblib'),'dataset_manifest_sha256':digest(D/'manifest.json'),'artifact_bytes':(dest/'pipeline.joblib').stat().st_size,'features':X,'target':Y,'units':'litres','provenance':'Generated operational data; no commercial validation.'}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); (dest/'metadata.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return result
def verify(source):
    dest=ROOT/'SAVED_MODELS'/'ML04'/source; meta=json.loads((dest/'metadata.json').read_text()); assert digest(dest/'pipeline.joblib')==meta['artifact_sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest_sha256']; model=joblib.load(dest/'pipeline.joblib'); te=load('test'); pred=model.predict(te[X]); ref=pd.read_csv(P/'RESULTS'/source/'predictions.csv'); assert np.allclose(pred,ref.prediction); assert np.isclose(metrics(te[Y],pred)['mae'],meta['test']['mae']); print('ML04 verification passed'); return meta
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['generate','train','verify']); ap.add_argument('--source',choices=['supplied','local'],default='local'); a=ap.parse_args(); {'generate':lambda:generate(),'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
