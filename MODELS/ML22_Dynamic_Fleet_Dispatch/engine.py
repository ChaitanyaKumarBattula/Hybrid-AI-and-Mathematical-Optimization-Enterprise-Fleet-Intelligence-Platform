import numpy as np,pandas as pd,json,hashlib,argparse,time
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'DATASETS'; R=P/'RESULTS'; H=24; CAP=12; SHAPE=(13,3,2,4); SEEDS=[22,42,62,82,102]; N=2000
CONFIGS=[(.08,.90),(.15,.95),(.25,.95)]
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,o): p.write_text(json.dumps(o,indent=2,sort_keys=True))
def scenarios(seed,n):
 r=np.random.default_rng(seed); d=np.empty((n,H+1),int); t=np.empty_like(d); d[:,0]=r.integers(3,size=n); t[:,0]=r.integers(2,size=n)
 for i in range(H):
  d[:,i+1]=np.where(r.random(n)<.8,d[:,i],r.integers(3,size=n)); t[:,i+1]=np.where(r.random(n)<.7,t[:,i],r.integers(2,size=n))
 return d,t,r.poisson(np.take([2.,5.,8.],d[:,1:])),r.binomial(1,.15,(n,H)),r.integers(0,9,n)
def step(b,a,t,arr,shock):
 s=min(b,max(0,a*(4-t)-shock)); p=b-s+arr; lost=max(0,p-CAP); return min(CAP,p),s,lost,4*s-5.5*a-1.5*(b-s)-6*lost

def generate():
 for name,seed,n in [('validation',12001,300),('test',12002,500),('stress',12003,500)]:
  d,t,a,s,b=scenarios(seed,n)
  if name=='stress': a+=2; t[:]=1
  np.savez_compressed(D/f'{name}.npz',regime=d,traffic=t,arrivals=a,shock=s,backlog=b)
 dump(D/'manifest.json',{'provenance':'Programmatically generated dispatch simulator scenarios, independent seeds','files':{f.name:digest(f) for f in D.glob('*.npz')}})
def load(name):
 with np.load(D/f'{name}.npz') as z: return tuple(z[k] for k in ['regime','traffic','arrivals','shock','backlog'])
def learn(alpha,gamma,seed):
 d,t,ar,sh,initial=scenarios(seed,N); rng=np.random.default_rng(seed+999); q=np.zeros(SHAPE); visits=np.zeros(SHAPE,int); history=[]
 for e in range(N):
  b=int(initial[e]); eps=max(.05,1-e/(N*.75)); total=0.
  for i in range(H):
   s=(b,d[e,i],t[e,i]); a=int(rng.integers(4) if rng.random()<eps else q[s].argmax()); nxt,_,_,r=step(b,a,t[e,i],ar[e,i],sh[e,i]); target=r+(gamma*q[nxt,d[e,i+1],t[e,i+1]].max() if i<H-1 else 0); q[s+(a,)]+=alpha*(target-q[s+(a,)]); visits[s+(a,)]+=1; total+=r; b=nxt
  history.append(total)
 return q,visits,history

def evaluate(policy,data):
 d,t,ar,sh,b=data; b=b.copy(); n=len(b); total=np.zeros(n); served=np.zeros(n); lost=np.zeros(n); fleet=np.zeros(n); waiting=np.zeros(n)
 for i in range(H):
  if isinstance(policy,np.ndarray): a=policy[b,d[:,i],t[:,i]].argmax(axis=1)
  elif policy=='greedy': a=np.minimum(3,np.ceil(b/(4-t[:,i])).astype(int))
  elif policy in ('fixed1','fixed2','fixed3'): a=np.full(n,int(policy[-1]))
  else: raise ValueError(policy)
  s=np.minimum(b,np.maximum(0,a*(4-t[:,i])-sh[:,i])); pending=b-s+ar[:,i]; l=np.maximum(0,pending-CAP); total+=4*s-5.5*a-1.5*(b-s)-6*l; served+=s; lost+=l; fleet+=a; waiting+=b-s; b=np.minimum(CAP,pending)
 return pd.DataFrame({'reward':total,'served':served,'lost':lost,'fleet_shifts':fleet,'waiting':waiting,'terminal_backlog':b})
def summary(df): return {k:float(v) for k,v in df.mean().items()}|{'reward_std':float(df.reward.std()),'reward_se':float(df.reward.sem())}
def train(source):
 start=time.perf_counter()
 if not (D/'manifest.json').exists(): generate()
 val=load('validation'); test=load('test'); stress=load('stress'); tuning=[]; runs={}; rows=[]
 for alpha,gamma in CONFIGS:
  key=(alpha,gamma); runs[key]=[]
  for seed in SEEDS:
   q,v,h=learn(alpha,gamma,seed); score=summary(evaluate(q,val))['reward']; runs[key].append((q,v,h,score)); rows.extend({'alpha':alpha,'gamma':gamma,'seed':seed,'episode':i+1,'reward':r} for i,r in enumerate(h))
  scores=[x[3] for x in runs[key]]; tuning.append({'alpha':alpha,'gamma':gamma,'validation_mean_reward':float(np.mean(scores)),'validation_seed_sd':float(np.std(scores))})
 best=max(tuning,key=lambda x:x['validation_mean_reward']); chosen=runs[(best['alpha'],best['gamma'])]; ix=int(np.argmax([x[3] for x in chosen])); q,v,h,_=chosen[ix]; model={'q':q.tolist(),'visits':v.tolist(),'alpha':best['alpha'],'gamma':best['gamma'],'seed':SEEDS[ix]}
 policies={'Q-learning':q,'Fixed 1':'fixed1','Fixed 2':'fixed2','Fixed 3':'fixed3','Greedy backlog':'greedy'}
 result={'configuration':best,'selected_seed':SEEDS[ix],'tuning':tuning,'test':{k:summary(evaluate(p,test)) for k,p in policies.items()},'stress':{k:summary(evaluate(p,stress)) for k,p in policies.items()},'seed_test':[{'seed':s,**summary(evaluate(x[0],test))} for s,x in zip(SEEDS,chosen)],'visited_state_actions':int((v>0).sum()),'possible_state_actions':int(v.size),'training_episodes_per_run':N,'runs':len(CONFIGS)*len(SEEDS),'runtime_seconds':time.perf_counter()-start}
 out=ROOT/'SAVED_MODELS'/'ML22'/source; out.mkdir(parents=True,exist_ok=True); dump(out/'model.json',model); dump(out/'metadata.json',{'sha256':digest(out/'model.json'),'metrics':result,'dataset_manifest':digest(D/'manifest.json')})
 if source=='supplied':
  dump(R/'metrics.json',result); pd.DataFrame(rows).to_csv(R/'training_history.csv',index=False); evaluate(q,test).to_csv(R/'test_episodes.csv',index=False)
 print(json.dumps(result,indent=2)); return result

def verify(source):
 p=ROOT/'SAVED_MODELS'/'ML22'/source; meta=json.loads((p/'metadata.json').read_text()); assert digest(p/'model.json')==meta['sha256']; assert digest(D/'manifest.json')==meta['dataset_manifest']; assert all(digest(D/k)==v for k,v in json.loads((D/'manifest.json').read_text())['files'].items()); q=np.array(json.loads((p/'model.json').read_text())['q']); assert q.shape==SHAPE and np.isfinite(q).all(); actual=summary(evaluate(q,load('test'))); assert all(np.isclose(v,meta['metrics']['test']['Q-learning'][k]) for k,v in actual.items()); print('PASS',actual)
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['generate','train','verify']); ap.add_argument('--source',choices=['local','supplied'],default='local'); a=ap.parse_args(); {'generate':generate,'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
