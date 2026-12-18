"""Inference only. Trusted, checksum-verified V22 artifacts; no fit/train calls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
import hashlib, importlib.util, json, functools, math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[1]
TITLES=[('Travel-Time Prediction','Random Forest Regressor','⏱'),('Late-Delivery Risk','XGBoost Classifier','◷'),('Demand Forecasting','SARIMA','↗'),('Fuel Consumption','Gradient Boosting','⛽'),('Vehicle Breakdown','Logistic Regression','⚙'),('Vehicle Anomalies','Isolation Forest','〽'),('Delivery Zones','DBSCAN','◎'),('Customer Segmentation','K-Means','♟'),('Delivery Failure','CatBoost Classifier','▣'),('Remaining Useful Life','Random Survival Forest','♥'),('Travel-Time Uncertainty','Quantile Regression','↔'),('Traffic Congestion','Support Vector Machine','🚦'),('Loading-Time Prediction','Extra Trees Regressor','▤'),('Order Cancellation','LightGBM Classifier','⊗'),('Depot Workload','Holt-Winters','▥'),('Fuel Anomalies','Local Outlier Factor','◉'),('Shipment Consolidation','FP-Growth','◇'),('Carrier Recommendation','Collaborative Filtering','★'),('Route Ranking','LambdaMART','⇅'),('Vehicle Fault Diagnosis','Bayesian Network','⌘'),('Telemetry Compression','Principal Component Analysis','⊞'),('Dynamic Fleet Dispatch','Q-Learning','↻')]
STATUS={6:'Experimental: baseline outperformed this model on AP and F2.',9:'Advisory only.',10:'Advisory; custom survival forest.',11:'Experimental: observed interval coverage below nominal.',12:'Advisory only.',14:'Advisory; baseline wins some metrics.',16:'Advisory only.',17:'Advisory association rules, not causal.',18:'Advisory; known customers only.',19:'Experimental: baseline outperformed ranking model.',20:'Advisory; cooling fault recall is limited.',21:'Analytical use only.',22:'Experimental: greedy baseline better under stress.'}
ART={3:'model.pkl',9:'model.cbm',10:'forest.joblib',15:'models.joblib',17:'rules.json',18:'model.npz',19:'model.txt',20:'model.json',21:'model.json',22:'model.json'}
def mid(n):return f'ML{n:02d}'
def folder(n):return next((ROOT/'MODELS').glob(mid(n)+'_*'))
def dest(n):return ROOT/'SAVED_MODELS'/mid(n)/'supplied'
@functools.lru_cache(maxsize=22)
def engine(n):
 spec=importlib.util.spec_from_file_location('fleet_engine_'+mid(n),folder(n)/'engine.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@functools.lru_cache(maxsize=22)
def meta(n):return json.loads((dest(n)/'metadata.json').read_text())
def verify_artifact(n):
 p=dest(n)/ART.get(n,'pipeline.joblib'); m=meta(n); expected=next((m[k] for k in ('artifact_sha256','model_sha256','artifact_hash','sha256') if k in m),None)
 if n==3:expected=m['artifacts'][p.name]
 if not expected or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise RuntimeError(mid(n)+' artifact checksum mismatch')
 return p
@functools.lru_cache(maxsize=22)
def artifact(n):
 p=verify_artifact(n)
 if n==3:
  from statsmodels.tsa.statespace.sarimax import SARIMAXResults
  return SARIMAXResults.load(p)
 if n==9:return engine(n).load_model('supplied')[0]
 if n==19:
  import lightgbm as lgb
  return lgb.Booster(model_file=str(p))
 if p.suffix=='.json':return json.loads(p.read_text())
 if p.suffix=='.npz':
  with np.load(p,allow_pickle=False) as z:return dict(z)
 return joblib.load(p)
def native(x):
 if isinstance(x,np.generic):return native(x.item())
 if isinstance(x,np.ndarray):return native(x.tolist())
 if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [native(v) for v in x]
 if isinstance(x,float) and not math.isfinite(x):return None
 return x
@functools.lru_cache(maxsize=22)
def schema(n):
 e=engine(n)
 if n in (3,15):return [{'name':'horizon','type':'integer','default':7,'min':1,'max':28}]+([{'name':'depot','type':'choice','choices':e.DEPOTS,'default':e.DEPOTS[0]}] if n==15 else [])
 if n==17:return [{'name':'items','type':'multi','choices':e.ITEMS,'default':e.ITEMS[:1]}]
 if n==18:
  d=e.load();return [{'name':'customer_id','type':'choice','choices':sorted(d.customer_id.unique().tolist()),'default':str(d.customer_id.iloc[0])},{'name':'k','type':'integer','min':1,'max':30,'default':5}]
 if n==22:return [{'name':k,'type':'integer','min':0,'max':v,'default':d} for k,v,d in [('backlog',12,6),('demand_regime',2,1),('traffic_regime',1,0)]]
 features=next(getattr(e,k) for k in ('FEATURES','X','F') if hasattr(e,k))
 if n in (19,20,21):
  d=e.load();d=d[d.split=='test']
 else:d=pd.read_csv(folder(n)/'DATASETS'/'test.csv')
 sample=d[features].dropna().iloc[0]; fields=[]
 for k in features:
  col=d[k]; v=native(sample[k]);
  if pd.api.types.is_numeric_dtype(col):
   lo,hi=float(col.min()),float(col.max()); typ='number'
   if k in ('latitude','longitude'):lo,hi=(-90,90) if k=='latitude' else (-180,180)
   if k.endswith('fraction') or k in ('traffic_index','address_quality','upstream_occupancy','reliability','traffic','stock_availability'):lo,hi=0,1
   if k in ('departure_hour','order_hour'):lo,hi=0,23
   if n==20 or k in ('truck','payment_confirmed','appointment_confirmed','incident_indicator','rain_indicator'):lo,hi=0,1;typ='integer'
   if n in (1,2):lo,hi={'distance_km':(.1,150),'historical_speed_kph':(20,95),'available_minutes':(1,2000),'stops_before':(0,5),'loading_delay_minutes':(0,120)}.get(k,(lo,hi))
   fields.append(dict(name=k,type=typ,min=lo,max=hi,default=v))
  else:fields.append(dict(name=k,type='choice',choices=sorted(col.dropna().unique().tolist()),default=v))
 return fields
def validate(n,data):
 fields=schema(n)
 if not isinstance(data,dict) or set(data)!=set(f['name'] for f in fields):raise ValueError('Input fields must match the model schema exactly')
 out={}
 for f in fields:
  k=f['name'];v=data[k];t=f['type']
  if t=='multi':
   if not isinstance(v,list) or not v or any(not isinstance(x,str) or x not in f['choices'] for x in v):raise ValueError('Select known shipment items')
  elif t=='choice':
   if v not in f['choices']:raise ValueError('Invalid '+k)
  else:
   if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not f['min']<=v<=f['max'] or (t=='integer' and int(v)!=v):raise ValueError('Invalid '+k+'; expected '+str(f['min'])+' to '+str(f['max']))
   if t=='integer':v=int(v)
  out[k]=v
 return out
def defaults(n):return {f['name']:f['default'] for f in schema(n)}
def run(n,data):
 e=engine(n);m=artifact(n);a=meta(n)
 if n==19:
  rows=data.get('routes') if isinstance(data,dict) else None
  if not isinstance(rows,list) or not 2<=len(rows)<=20:raise ValueError('Provide 2–20 alternative routes')
  rows=[validate(n,r) for r in rows]; s=m.predict(pd.DataFrame(rows)[e.FEATURES],num_threads=2);return {'ranked_routes':[{'route':int(i+1),'ranking_score':float(s[i])} for i in np.argsort(-s,kind='stable')]}
 d=validate(n,data);df=pd.DataFrame([d]);r={}
 if n==1:r={'travel_minutes':e.predict(d)}
 elif n==2:r=e.predict(d)
 elif n==3:
  p=m.get_forecast(d['horizon']);ci=p.conf_int();r={'forecast':[{'date':str(i.date()),'orders':float(v),'lower_95':float(ci.iloc[j,0]),'upper_95':float(ci.iloc[j,1])} for j,(i,v) in enumerate(p.predicted_mean.items())]}
 elif n in (4,13):r={('fuel_litres' if n==4 else 'loading_minutes'):float(m.predict(df)[0])}
 elif n in (5,9,14):
  p=float(m.predict_proba(df)[0,1]) if n==5 else float(e.predict(m,df)[0]);r={'probability':p,'threshold':a['threshold'],'risk_flag':p>=a['threshold']}
 elif n in (6,16):
  s=float(e.scores(m,df)[0]);r={'anomaly_score':s,'threshold':a['threshold'],'anomaly_flag':s>=a['threshold']}
 elif n==7:r={'zone':int(e.assign(m,df)[0]),'note':'-1 means outside learned core regions'}
 elif n==8:r={'cluster':int(e.predict(m,df)[0]),'note':'Cluster identifiers are not ordered scores'}
 elif n==10:
  s=e.predict(m,df)[0];r={'survival_curve':[{'day':int(t),'survival_probability':float(p)} for t,p in zip(e.GRID,s)],'median_survival_days':next((int(t) for t,p in zip(e.GRID,s) if p<=.5),None),'note':'Null median means not reached within model horizon'}
 elif n==11:r=dict(zip(['p10_minutes','p50_minutes','p90_minutes'],e.predict(m,df)[0]))
 elif n==12:r={'congestion_class':str(m.predict(df)[0])}
 elif n==15:
  p=e.forecast(m[d['depot']],d['horizon']);r={'depot':d['depot'],'forecast':[{'day_ahead':i+1,'orders':float(v)} for i,v in enumerate(p)]}
 elif n==17:r={'matching_rules':e.recommend(d['items'])}
 elif n==18:r={'recommendations':[{'carrier':k,'estimated_rating':v} for k,v in e.recommend(d['customer_id'],d['k'])]}
 elif n==20:
  p=e.predict(m,df[e.FEATURES])[0];r={'most_likely_fault':e.CLASSES[int(p.argmax())],'probabilities':dict(zip(e.CLASSES,p))}
 elif n==21:
  z=e.encode(m,df[e.FEATURES])[0];r={'compressed_components':z,'reconstructed_telemetry':dict(zip(e.FEATURES,e.decode(m,z)[0])),'retained_variance':sum(m['variance_ratio'][:len(z)])}
 elif n==22:
  q=np.asarray(m['q'])[d['backlog'],d['demand_regime'],d['traffic_regime']];r={'vehicles_to_dispatch':int(q.argmax()),'action_values':dict(zip(['0 vehicles','1 vehicle','2 vehicles','3 vehicles'],q)),'note':'Demand regime 0/1/2 = low/medium/high; traffic 0/1 = ordinary/heavy'}
 return native(r)
