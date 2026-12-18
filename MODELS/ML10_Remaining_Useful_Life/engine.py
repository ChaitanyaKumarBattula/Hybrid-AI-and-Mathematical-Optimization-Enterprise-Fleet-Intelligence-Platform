import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import numpy as np,pandas as pd,joblib,json,hashlib,time,argparse
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent; D=P/'DATASETS'; R=P/'RESULTS'; S=P.parents[1]/'SAVED_MODELS'/'ML10'; F=['age_years','odometer_km','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage','weekly_km']; GRID=np.arange(0,366,5)
def dump(p,o): p.write_text(json.dumps(o,indent=2))
def generate():
 r=np.random.default_rng(1010); n=5000; age=r.uniform(.5,14,n); odo=age*r.uniform(8000,26000,n); service=r.integers(0,240,n); temp=r.normal(88+age*.5,5,n); vib=r.lognormal(-.2+age*.08,.35,n); batt=r.normal(12.7-age*.035,.25,n); weekly=r.uniform(100,2200,n)
 z=.09*(age-6)+.003*(service-100)+.05*(temp-90)+.4*(vib-1.5)-.6*(batt-12.4)+.0003*(weekly-1000)+.000002*(odo-100000)+.25*(vib>2)*(temp>95)
 eventtime=240*(-np.log(r.uniform(size=n))/np.exp(z))**(1/1.5); censor=r.uniform(70,365,n); df=pd.DataFrame(dict(asset_id=[f'RUL{i:05}' for i in range(n)],age_years=age,odometer_km=odo,days_since_service=service,engine_temp_c=temp,vibration_mm_s=vib,battery_voltage=batt,weekly_km=weekly,duration_days=np.minimum(eventtime,censor),event=(eventtime<=censor).astype(int)))
 for col in ['engine_temp_c','vibration_mm_s']: df.loc[r.random(n)<.015,col]=np.nan
 for name,frame in [('raw',df),('train',df.iloc[:3500]),('validation',df.iloc[3500:4250]),('test',df.iloc[4250:])]: frame.to_csv(D/f'{name}.csv',index=False)
 dump(D/'manifest.json',{'provenance':'Programmatically generated independent asset histories; right censoring represents end of follow-up, not failure. Not commercial observations.','seed':1010,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob('*.csv')}})
def read(name):return pd.read_csv(D/f'{name}.csv')
def km(t,e):
 u=np.unique(t[e==1]); risk=np.array([(t>=v).sum() for v in u]); deaths=np.array([((t==v)&(e==1)).sum() for v in u]); s=np.cumprod(1-deaths/risk); idx=np.searchsorted(u,GRID,side='right')-1; return np.r_[1.,s][idx+1]
def tree(x,t,e,r,depth,maxdepth,leaf):
 if depth>=maxdepth or len(t)<2*leaf or e.sum()<5:return km(t,e)
 # log-rank statistic at ordered distinct event times; ties in bootstrap handled explicitly
 order=np.argsort(t); ts=t[order]; es=e[order]; u,first=np.unique(ts,return_index=True); d=np.add.reduceat(es,first); risk=len(t)-first; best=(0,None,None)
 for j in r.choice(x.shape[1],min(3,x.shape[1]),replace=False):
  for v in np.unique(np.quantile(x[:,j],[.2,.4,.6,.8])):
   a=x[:,j]<=v
   if min(a.sum(),(~a).sum())<leaf:continue
   aa=a[order].astype(int); ar=np.cumsum(aa[::-1])[::-1][first]; ad=np.add.reduceat(aa*es,first); p=ar/risk; var=np.sum(d*p*(1-p)*np.maximum(risk-d,0)/np.maximum(risk-1,1)); score=(np.sum(ad-d*p)**2)/(var+1e-9)
   if score>best[0]:best=(score,j,v)
 if best[1] is None:return km(t,e)
 _,j,v=best; a=x[:,j]<=v; return (int(j),float(v),tree(x[a],t[a],e[a],r,depth+1,maxdepth,leaf),tree(x[~a],t[~a],e[~a],r,depth+1,maxdepth,leaf))
def fit(df,depth=5,leaf=30,nt=24):
 med=df[F].median().to_numpy(); x=df[F].fillna(dict(zip(F,med))).to_numpy(); t=df.duration_days.to_numpy(); e=df.event.to_numpy(); r=np.random.default_rng(42); forest=[]
 for _ in range(nt):
  i=r.integers(0,len(df),len(df)); forest.append(tree(x[i],t[i],e[i],r,0,depth,leaf))
 return {'median':med,'forest':forest,'features':F,'grid':GRID,'config':[depth,leaf,nt]}
def predict(model,df):
 x=df[F].fillna(dict(zip(F,model['median']))).to_numpy(); out=np.zeros((len(x),len(GRID)))
 def walk(node,ix):
  if isinstance(node,tuple):
   j,v,l,r=node; a=x[ix,j]<=v; walk(l,ix[a]);walk(r,ix[~a])
  else:out[ix]+=node
 for tr in model['forest']:walk(tr,np.arange(len(x)))
 return out/len(model['forest'])
def concordance(df,risk):
 t=df.duration_days.to_numpy(); e=df.event.to_numpy(); valid=(t[:,None]<t[None,:])&(e[:,None]==1); diff=risk[:,None]-risk[None,:]; return float(((diff>0)&valid).sum()+.5*((diff==0)&valid).sum())/valid.sum()
def evaluate(df,s):
 # complete ascertainment at horizon; excludes censored before horizon, not IPCW
 risk=1-s[:,18]; known=(df.duration_days>=90)|((df.duration_days<90)&(df.event==1)); y=((df.duration_days<90)&(df.event==1)).astype(int); return {'c_index':concordance(df,1-s.mean(axis=1)),'brier_90_known':float(np.mean((risk[known]-y[known])**2)),'known_90':int(known.sum())}
def train(source):
 start=time.monotonic(); a,b,c=[read(k) for k in ['train','validation','test']]; tuning=[]; models=[]
 for depth,leaf in [(4,40),(5,30),(6,25)]:
  m=fit(a,depth,leaf); models.append(m); tuning.append({'depth':depth,'leaf':leaf,**evaluate(b,predict(m,b))})
 i=int(np.argmax([x['c_index'] for x in tuning])); m=models[i]; s=predict(m,c); base=np.tile(km(a.duration_days.to_numpy(),a.event.to_numpy()),(len(c),1)); metrics={'test':evaluate(c,s),'baseline':evaluate(c,base),'tuning':tuning,'selected':m['config'],'seconds':time.monotonic()-start,'event_fraction':float(c.event.mean()),'restricted_mean_horizon_days':365}; learning=[]
 for n in [500,1500,3500]:
  q=m if n==3500 else fit(a.iloc[:n],*m['config']);learning.append({'records':n,**evaluate(b,predict(q,b))})
 metrics['learning']=learning; rng=np.random.default_rng(43); imp=[]
 for f in F:
  d=b.copy();d[f]=rng.permutation(d[f]);imp.append({'feature':f,'c_index_drop':tuning[i]['c_index']-evaluate(d,predict(m,d))['c_index']})
 metrics['importance']=imp; folder=S/source;folder.mkdir(parents=True,exist_ok=True);joblib.dump(m,folder/'forest.joblib',compress=3);dump(folder/'metadata.json',{'algorithm':'Random Survival Forest — custom log-rank trees with Kaplan–Meier leaves','features':F,'metrics':metrics,'artifact_sha256':hashlib.sha256((folder/'forest.joblib').read_bytes()).hexdigest(),'provenance':'Generated operational histories; no commercial validation.'});
 if source=='supplied':dump(R/'metrics.json',metrics);pd.DataFrame(s,columns=[str(v) for v in GRID]).to_csv(R/'test_survival.csv',index=False)
 print(json.dumps(metrics));return metrics
def verify(source):
 f=S/source; meta=json.loads((f/'metadata.json').read_text());assert hashlib.sha256((f/'forest.joblib').read_bytes()).hexdigest()==meta['artifact_sha256']; m=joblib.load(f/'forest.joblib');s=predict(m,read('test'));assert np.all(np.diff(s,axis=1)<=1e-10) and np.all((s>=0)&(s<=1)); assert abs(evaluate(read('test'),s)['c_index']-meta['metrics']['test']['c_index'])<1e-10;print('Verified',source)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='local');a=p.parse_args(); {'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
