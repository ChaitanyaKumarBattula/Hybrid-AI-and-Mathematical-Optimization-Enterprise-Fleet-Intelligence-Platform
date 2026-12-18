"""Discrete Bayesian network with exact marginalisation over missing binary evidence."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; DATA=P/'DATASETS'; RESULTS=P/'RESULTS'
FEATURES=['overdue_service','high_temperature','high_vibration','low_voltage','warning_light','power_loss']; CLASSES=['normal','engine','battery','cooling']; STATES=np.array(list(itertools.product([0,1],repeat=6)))
# Fixed domain-inspired structure, not learned causal structure. Fault and context predict symptoms; temperature affects warning and power; voltage affects warning.
PARENTS=[[],[0],[0],[0],[1,3],[1,2]]
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate():
 r=np.random.default_rng(2001); n=12000; overdue=r.binomial(1,.35,n); probs=np.array([[.75,.10,.08,.07],[.48,.23,.13,.16]]); fault=np.array([r.choice(4,p=probs[o]) for o in overdue]); temp=r.binomial(1,np.clip(np.array([.08,.48,.07,.82])[fault]+.08*overdue,0,1)); vib=r.binomial(1,np.array([.08,.78,.12,.22])[fault]); volt=r.binomial(1,np.array([.07,.11,.84,.12])[fault]); warning=r.binomial(1,np.clip(.07+.43*temp+.36*volt+.10*(fault!=0),0,.96)); power=r.binomial(1,np.clip(.06+.30*temp+.32*vib+.18*(fault==1),0,.96)); d=pd.DataFrame(dict(record_id=np.arange(n),overdue_service=overdue,high_temperature=temp,high_vibration=vib,low_voltage=volt,warning_light=warning,power_loss=power,fault=fault,split=np.repeat(['train','validation','test'],[8400,1800,1800]))); d.to_csv(DATA/'diagnostics.csv',index=False); dump(DATA/'manifest.json',{'provenance':'Programmatically generated independent diagnostic records with designed dependencies and one fault per record. No commercial vehicle measurements.','files':{'diagnostics.csv':sha(DATA/'diagnostics.csv')}})
def load():return pd.read_csv(DATA/'diagnostics.csv')
def fit(d,alpha=1,naive=False):
 x=d[FEATURES].to_numpy(int); y=d.fault.to_numpy(int); prior=(np.bincount(y,minlength=4)+alpha)/(len(y)+4*alpha); joint=np.broadcast_to(prior,(64,4)).copy(); cpts=[]
 for j,parents in enumerate(PARENTS):
  parents=[] if naive else parents; table=[]
  for c in range(4):
   for vals in itertools.product([0,1],repeat=len(parents)):
    mask=y==c; state_mask=np.ones(64,bool)
    for k,v in zip(parents,vals):mask &= x[:,k]==v; state_mask &= STATES[:,k]==v
    p=(x[mask,j].sum()+alpha)/(mask.sum()+2*alpha); joint[state_mask,c]*=np.where(STATES[state_mask,j]==1,p,1-p);table.append({'fault':c,'parents':list(vals),'p_one':float(p)})
  cpts.append(table)
 return {'alpha':alpha,'naive':naive,'prior':prior.tolist(),'joint':joint.tolist(),'cpts':cpts}
def predict(model,x):
 x=np.asarray(x,float); x=np.atleast_2d(x)
 if x.shape[1]!=6 or not np.all(np.isnan(x)|np.isin(x,[0,1])):raise ValueError('Expected six binary or missing observations')
 joint=np.asarray(model['joint']); out=[]
 for row in x:
  mask=np.all(np.isnan(row)|(STATES==row),axis=1); p=joint[mask].sum(axis=0);out.append(p/p.sum())
 return np.asarray(out)
def evaluate(y,p):
 pred=p.argmax(1);return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',labels=range(4),zero_division=0)),'log_loss':float(log_loss(y,p,labels=range(4))),'brier':float(np.mean(np.sum((p-np.eye(4)[np.asarray(y,int)])**2,axis=1)))}
def train(source):
 start=time.perf_counter();d=load();tr=d.query('split=="train"');va=d.query('split=="validation"');te=d.query('split=="test"');trials=[]
 for a in [.5,1.,5.]:
  m=fit(tr,a);trials.append({'alpha':a,**evaluate(va.fault,predict(m,va[FEATURES]))})
 a=min(trials,key=lambda t:t['log_loss'])['alpha'];m=fit(tr,a);baseline=fit(tr,a,True);p=predict(m,te[FEATURES]);b=predict(baseline,te[FEATURES]); missing=te[FEATURES].to_numpy(float);missing[:,[1,3]]=np.nan;out=ROOT/'SAVED_MODELS'/'ML20'/source;out.mkdir(parents=True,exist_ok=True);dump(out/'model.json',m);result={'selected_alpha':a,'trials':trials,'test':evaluate(te.fault,p),'baseline':evaluate(te.fault,b),'missing_temperature_voltage':evaluate(te.fault,predict(m,missing)),'baseline_missing':evaluate(te.fault,predict(baseline,missing)),'confusion':confusion_matrix(te.fault,p.argmax(1),labels=range(4)).tolist(),'seconds':time.perf_counter()-start,'artifact_bytes':(out/'model.json').stat().st_size,'artifact_sha256':sha(out/'model.json')};dump(out/'metadata.json',result)
 if source=='supplied':dump(RESULTS/'metrics.json',result);te.assign(**{f'p_{c}':p[:,i] for i,c in enumerate(CLASSES)}).to_csv(RESULTS/'test_predictions.csv',index=False)
 else:dump(RESULTS/'local_metrics.json',result)
 print(json.dumps(result,indent=2))
def verify(source):
 out=ROOT/'SAVED_MODELS'/'ML20'/source;m=json.loads((out/'model.json').read_text());meta=json.loads((out/'metadata.json').read_text());assert sha(out/'model.json')==meta['artifact_sha256'];te=load().query('split=="test"');actual=evaluate(te.fault,predict(m,te[FEATURES]));assert all(abs(actual[k]-v)<1e-10 for k,v in meta['test'].items());print('PASS',actual)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='supplied');a=p.parse_args();generate() if a.action=='generate' else train(a.source) if a.action=='train' else verify(a.source)
