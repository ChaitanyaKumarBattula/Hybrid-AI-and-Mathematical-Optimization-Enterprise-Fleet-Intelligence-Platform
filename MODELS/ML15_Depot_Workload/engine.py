import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
import argparse, hashlib, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; R=P/'RESULTS'; S=ROOT/'SAVED_MODELS'/'ML15'; DEPOTS=['D01','D02','D03']; CONFIGS=[('add',None),('add','add'),('mul','add'),('add','damped')]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    src=ROOT/'MODELS'/'ML03_Demand_Forecasting'/'DATASETS'; rng=np.random.default_rng(1515); frames=[]
    for split in ['train','validation','test']:
        a=pd.read_csv(src/f'{split}.csv',parse_dates=['date']); rows=[]
        for row in a.itertuples():
            day=row.date.dayofweek; t=(row.date-pd.Timestamp('2020-01-01')).days
            w=np.array([.42+.05*np.sin(2*np.pi*day/7),.34+.035*np.cos(2*np.pi*t/365.25),.24]); w/=w.sum()
            counts=rng.multinomial(int(row.orders),w)
            rows.extend((row.date,d,int(n)) for d,n in zip(DEPOTS,counts))
        f=pd.DataFrame(rows,columns=['date','depot_id','orders']); f.to_csv(D/f'{split}.csv',index=False); frames.append(f)
    pd.concat(frames).to_csv(D/'operational_records.csv',index=False)
    (D/'DATA_DICTIONARY.csv').write_text('field,type,meaning\ndate,date,Daily order arrival date\ndepot_id,category,Fictional depot identifier\norders,integer,Daily order count allocated from ML03 totals\n')
    (D/'manifest.json').write_text(json.dumps({'provenance':'Programmatically generated depot allocations of ML03 operational simulation order totals; not commercial observations','seed':1515,'files':{p.name:digest(p) for p in sorted(D.glob('*.csv'))}},indent=2))
def read(split):return pd.read_csv(D/f'{split}.csv',parse_dates=['date'])
def series(split,depot):return read(split).query('depot_id == @depot').set_index('date').orders.astype(float).asfreq('D')
def fit(y,c):
    seasonal,trend=c
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        m=ExponentialSmoothing(y,trend='add' if trend=='damped' else trend,damped_trend=trend=='damped',seasonal=seasonal,seasonal_periods=7,initialization_method='estimated').fit(optimized=True,use_brute=False)
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        print('Convergence warning; using fitted coefficients for forecast, recorded in log')
    return m
def forecast(m,horizon=14):
    if not isinstance(horizon,int) or not 1<=horizon<=28:raise ValueError('horizon must be 1–28 days')
    return np.maximum(0,np.asarray(m.forecast(horizon)))
def score(y,p):
    y=np.asarray(y);p=np.asarray(p);return {'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2))),'smape':float(100*np.mean(2*np.abs(y-p)/np.maximum(np.abs(y)+np.abs(p),1e-9))),'bias':float(np.mean(p-y))}
def rolling(history,future,c,depot):
    rows=[]
    for i in range(0,len(future),7):
        hist=pd.concat([history,future.iloc[:i]]);target=future.iloc[i:i+7];m=fit(hist,c);p=forecast(m,len(target));base=np.asarray(hist.iloc[-7:])[:len(target)]
        rows.extend(zip(target.index,[depot]*len(target),target,p,base))
    return pd.DataFrame(rows,columns=['date','depot_id','actual','prediction','baseline'])
def train(source='supplied'):
    start=time.monotonic(); tuning=[]; predictions=[]; learning=[]; models={}; selection={}
    for d in DEPOTS:
        a,b,c=[series(s,d) for s in ['train','validation','test']]; candidates=[]
        for cfg in CONFIGS:
            try:
                parts=[]
                for i in [0,42,84,126]:
                    hist=pd.concat([a,b.iloc[:i]]);target=b.iloc[i:i+7];parts.extend(abs(target.values-forecast(fit(hist,cfg),7)))
                val=float(np.mean(parts));candidates.append((val,cfg));tuning.append([d,str(cfg),val,'ok'])
            except (ValueError,RuntimeError) as ex:tuning.append([d,str(cfg),None,str(ex)])
        best=min(candidates,key=lambda x:x[0])[1];selection[d]=list(best)
        for n in [365,730,1095,len(a)]:
            try:learning.append([d,n,score(b.iloc[:7],forecast(fit(a.iloc[-n:],best),7))['mae']])
            except RuntimeError:learning.append([d,n,None])
        predictions.append(rolling(pd.concat([a,b]),c,best,d));models[d]=fit(pd.concat([a,b,c]),best)
    pred=pd.concat(predictions,ignore_index=True);metrics={'model':score(pred.actual,pred.prediction),'baseline':score(pred.actual,pred.baseline),'per_depot':{d:score(g.actual,g.prediction) for d,g in pred.groupby('depot_id')},'selected':selection,'runtime_seconds':time.monotonic()-start,'evaluation':'7-day rolling forecasts, refit using prior observations only; deployment fit includes all observed dates after evaluation','provenance':'Programmatically generated depot order allocation, not measured commercial data'}
    out=S/source;out.mkdir(parents=True,exist_ok=True);joblib.dump(models,out/'models.joblib',compress=3);metrics['artifact_sha256']=digest(out/'models.joblib');(out/'metadata.json').write_text(json.dumps(metrics,indent=2))
    dest=R if source=='supplied' else R/'local';dest.mkdir(exist_ok=True);pred.to_csv(dest/'predictions.csv',index=False);pd.DataFrame(tuning,columns=['depot','configuration','validation_mae','status']).to_csv(dest/'tuning.csv',index=False);pd.DataFrame(learning,columns=['depot','training_days','validation_mae']).to_csv(dest/'learning.csv',index=False);(dest/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));return metrics

def load_model(source='supplied'):
    out=S/source;meta=json.loads((out/'metadata.json').read_text());assert digest(out/'models.joblib')==meta['artifact_sha256'];return joblib.load(out/'models.joblib'),meta

def verify(source='supplied'):
    models,meta=load_model(source);assert set(models)==set(DEPOTS)
    for d,m in models.items():
        p=forecast(m,28);assert len(p)==28 and np.isfinite(p).all() and (p>=0).all()
    print('Verified saved depot forecasts:',source);return meta
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['generate','train','verify']);ap.add_argument('--source',choices=['local','supplied'],default='supplied');args=ap.parse_args();{'generate':generate,'train':lambda:train(args.source),'verify':lambda:verify(args.source)}[args.action]()
