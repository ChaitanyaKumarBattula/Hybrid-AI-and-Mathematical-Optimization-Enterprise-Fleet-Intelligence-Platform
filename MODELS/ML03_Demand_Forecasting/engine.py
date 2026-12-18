import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='2'
from pathlib import Path
import argparse, hashlib, json, time, warnings, platform
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; C=P/'CHARTS'
SEED=3103

def write(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
    rng=np.random.default_rng(SEED); dates=pd.date_range('2020-01-01',periods=1825,freq='D'); t=np.arange(len(dates)); weekday=dates.dayofweek.to_numpy(); weekly=np.array([12,17,10,6,0,-28,-40])[weekday]; annual=15*np.sin(2*np.pi*t/365.25); shock=np.zeros(len(t)); e=rng.normal(0,9,len(t))
    for i in range(1,len(t)): shock[i]=.58*shock[i-1]+e[i]
    orders=rng.poisson(np.maximum(30,180+.035*t+weekly+annual+shock)); df=pd.DataFrame({'date':dates,'orders':orders}); df.to_csv(D/'operational_records.csv',index=False)
    for name,a,b in [('train',0,1461),('validation',1461,1643),('test',1643,1825)]: df.iloc[a:b].to_csv(D/f'{name}.csv',index=False)
    pd.DataFrame([['date','calendar date','Daily order arrival date; no missing days'],['orders','nonnegative integer','Network-level daily orders; generated operational history']]).to_csv(D/'DATA_DICTIONARY.csv',index=False,header=['field','type','meaning'])
    write(D/'manifest.json',{'provenance':'Programmatically generated operational simulation; not observed commercial data. Network-wide order totals, not a direct aggregation of ML01 trips.','seed':SEED,'rows':len(df),'files':{p.name:sha(p) for p in D.glob('*.csv')}})
def load(name): return pd.read_csv(D/f'{name}.csv',parse_dates=['date']).set_index('date').orders.asfreq('D').astype(float)
def fit(y,order,seasonal):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); r=SARIMAX(y,order=order,seasonal_order=seasonal,trend='c',enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=65)
    return r, [str(x.message) for x in w]
def score(y,p,scale):
    a=np.asarray(y); b=np.asarray(p); e=b-a
    return {'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(e.mean()),'mase':float(np.mean(abs(e))/scale),'smape':float(np.mean(200*abs(e)/np.maximum(abs(a)+abs(b),1)))}
def rolling(r,y,step=7):
    preds=[]; lows=[]; highs=[]
    for i in range(0,len(y),step):
        obs=y.iloc[i:i+step]; f=r.get_forecast(len(obs)); ci=f.conf_int(); preds.extend(np.maximum(0,f.predicted_mean)); lows.extend(np.maximum(0,ci.iloc[:,0])); highs.extend(np.maximum(0,ci.iloc[:,1])); r=r.extend(obs)
    return np.array(preds),np.array(lows),np.array(highs),r
def naive(history,y):
    h=list(history); pred=[]
    for i in range(0,len(y),7):
        obs=y.iloc[i:i+7]; pred.extend(h[-7:][:len(obs)]); h.extend(obs.tolist())
    return pred
CAND=[((1,0,0),(1,0,0,7)),((1,1,0),(1,0,0,7)),((1,0,1),(0,1,1,7)),((1,0,0),(0,1,1,7))]
def train(source):
    start=time.monotonic(); out=P/'RESULTS'/source; out.mkdir(parents=True,exist_ok=True); dest=ROOT/'SAVED_MODELS'/'ML03'/source; dest.mkdir(parents=True,exist_ok=True)
    tr,va,te=[load(n) for n in ('train','validation','test')]; scale=float(np.mean(abs(tr.to_numpy()[7:]-tr.to_numpy()[:-7]))); tuning=[]
    for o,s in CAND:
        r,w=fit(tr,o,s); p,_,_,_=rolling(r,va); tuning.append({'order':list(o),'seasonal_order':list(s),'validation_mae':score(va,p,scale)['mae'],'aic':float(r.aic),'converged':bool(r.mle_retvals['converged']),'warnings':' | '.join(w)})
    eligible=[x for x in tuning if x['converged']]; assert eligible,'No converged candidate'; best=min(eligible,key=lambda x:x['validation_mae']); pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    history=pd.concat([tr,va]); r,w=fit(history,tuple(best['order']),tuple(best['seasonal_order'])); assert r.mle_retvals['converged'],'Final refit failed to converge'; p,l,h,_=rolling(r,te); base=naive(history,te); pred=pd.DataFrame({'date':te.index,'actual':te.values,'prediction':p,'lower95':l,'upper95':h,'weekly_naive':base}); pred.to_csv(out/'predictions.csv',index=False)
    r.save(dest/'evaluation.pkl'); full,w2=fit(pd.concat([history,te]),tuple(best['order']),tuple(best['seasonal_order'])); assert full.mle_retvals['converged'],'Deployment refit failed'; full.save(dest/'model.pkl'); future=full.get_forecast(28); ci=future.conf_int(); pd.DataFrame({'date':future.predicted_mean.index,'forecast':np.maximum(0,future.predicted_mean),'lower95':np.maximum(0,ci.iloc[:,0]),'upper95':np.maximum(0,ci.iloc[:,1])}).to_csv(out/'future.csv',index=False)
    resid=r.resid.iloc[14:]; lb=acorr_ljungbox(resid,lags=[7,14,28],return_df=True); lb.to_csv(out/'ljung_box.csv'); pd.DataFrame({'parameter':r.params.index,'estimate':r.params.values,'p_value':r.pvalues.values}).to_csv(out/'parameters.csv',index=False)
    learn=[]
    for n in (365,730,1095,1461):
        q,_=fit(tr.iloc[-n:],tuple(best['order']),tuple(best['seasonal_order'])); v,_,_,_=rolling(q,va); learn.append({'days':n,'mae':score(va,v,scale)['mae'],'converged':bool(q.mle_retvals['converged'])})
    pd.DataFrame(learn).to_csv(out/'learning_curve.csv',index=False)
    meta={'model':'SARIMA','selected':best,'test':score(te,p,scale),'weekly_naive':score(te,base,scale),'interval_coverage':float(np.mean((te.values>=l)&(te.values<=h))),'mean_interval_width':float(np.mean(h-l)),'rows':{'train':len(tr),'validation':len(va),'test':len(te)},'evaluation_protocol':'Nonoverlapping seven-day forecasts, then update state with observed week; no parameter refit during test. Deployment refit on all records after evaluation.','provenance':'Generated operational history, no commercial validation.','warnings':w+w2,'seconds':time.monotonic()-start,'versions':{'python':platform.python_version(),'statsmodels':statsmodels.__version__},'dataset_manifest_sha256':sha(D/'manifest.json'),'artifacts':{k:sha(dest/k) for k in ('evaluation.pkl','model.pkl')}}; write(out/'metrics.json',meta); write(dest/'metadata.json',meta); print(json.dumps(meta,indent=2)); return meta
def verify(source):
    dest=ROOT/'SAVED_MODELS'/'ML03'/source; meta=json.loads((dest/'metadata.json').read_text()); assert sha(D/'manifest.json')==meta['dataset_manifest_sha256']; assert all(sha(dest/k)==v for k,v in meta['artifacts'].items()); mf=json.loads((D/'manifest.json').read_text()); assert all(sha(D/k)==v for k,v in mf['files'].items()); r=SARIMAXResults.load(dest/'evaluation.pkl'); te=load('test'); p,_,_,_=rolling(r,te); old=pd.read_csv(P/'RESULTS'/source/'predictions.csv'); np.testing.assert_allclose(p,old.prediction,rtol=1e-8); full=SARIMAXResults.load(dest/'model.pkl'); assert np.isfinite(full.get_forecast(28).predicted_mean).all(); print('ML03 verified')
def charts():
    tr=load('train'); va=load('validation'); te=load('test'); y=pd.concat([tr,va,te]); out=P/'RESULTS'/'supplied'; p=pd.read_csv(out/'predictions.csv',parse_dates=['date']); f=pd.read_csv(out/'future.csv',parse_dates=['date']);
    def save(name): plt.tight_layout(); plt.savefig(C/(name+'.png'),dpi=130); plt.close('all')
    plt.figure(figsize=(11,4)); plt.plot(tr,label='Training'); plt.plot(va,label='Validation'); plt.plot(te,label='Test'); plt.legend(); plt.title('Daily demand and chronological partitions'); save('01_history')
    plt.figure(figsize=(9,4)); plt.boxplot([tr[tr.index.dayofweek==i] for i in range(7)],tick_labels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); plt.title('Training demand by weekday'); save('02_weekday')
    STL(tr,period=7,robust=True).fit().plot(); save('03_decomposition')
    from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
    fig,ax=plt.subplots(2,1,figsize=(10,6)); plot_acf(tr.diff(7).dropna(),lags=35,ax=ax[0]); plot_pacf(tr.diff(7).dropna(),lags=35,ax=ax[1]); save('04_acf_pacf')
    t=pd.read_csv(out/'tuning.csv'); plt.figure(figsize=(9,4)); plt.bar(range(len(t)),t.validation_mae); plt.xticks(range(len(t)),[str(i+1) for i in range(len(t))]); plt.ylabel('MAE'); plt.title('Validation candidate comparison'); save('05_tuning')
    t=pd.read_csv(out/'learning_curve.csv'); plt.figure(figsize=(9,4)); plt.plot(t.days,t.mae,marker='o'); plt.title('History length vs validation MAE'); save('06_learning')
    plt.figure(figsize=(12,4)); plt.plot(p.date,p.actual,label='Observed'); plt.plot(p.date,p.prediction,label='SARIMA'); plt.fill_between(p.date,p.lower95,p.upper95,alpha=.18); plt.legend(); plt.title('Seven-day rolling holdout forecasts'); save('07_test')
    err=p.prediction-p.actual; fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].hist(err,bins=25); ax[1].scatter(p.prediction,err,s=9); ax[1].axhline(0); save('08_errors')
    plt.figure(figsize=(10,4)); plt.plot(y.iloc[-56:],label='History'); plt.plot(f.date,f.forecast,label='28-day forecast'); plt.fill_between(f.date,f.lower95,f.upper95,alpha=.2); plt.legend(); save('09_future')
    m=json.loads((out/'metrics.json').read_text()); plt.figure(figsize=(7,4)); plt.bar(['Weekly naive','SARIMA'],[m['weekly_naive']['mae'],m['test']['mae']]); plt.ylabel('MAE (orders)'); save('10_baseline')
    plt.figure(figsize=(9,4)); plt.bar(range(1,8),[np.mean(abs(err.iloc[i::7])) for i in range(7)]); plt.xlabel('Forecast lead day'); plt.ylabel('MAE'); save('11_horizon')
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('action',choices=['generate','train','verify','charts']); a.add_argument('--source',default='local',choices=['local','supplied']); args=a.parse_args(); {'generate':generate,'train':lambda:train(args.source),'verify':lambda:verify(args.source),'charts':charts}[args.action]()
