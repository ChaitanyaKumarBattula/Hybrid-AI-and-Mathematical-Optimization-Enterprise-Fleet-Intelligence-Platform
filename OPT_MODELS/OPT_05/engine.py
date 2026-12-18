"""Bounded exact constraint programming: finite domains, forward checking, branch-and-bound."""
import math
from copy import deepcopy
from scipy.optimize import milp, Bounds, LinearConstraint
import numpy as np
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal roster','Driver absent','Overlapping shifts','Rest conflict','Heavy licence required','Insufficient licensed drivers','Overtime prohibited','Zero shifts','Single shift','High overtime premium','Peak traffic','Invalid shift','Unavailable drivers','Exact rest boundary','Extra driver']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=dict(traffic_index=.2,distance_km=15,rest_minutes=60,drivers=[dict(available=True,licence='heavy',regular_minutes=180,max_minutes=360,rate=4,overtime_rate=7),dict(available=True,licence='light',regular_minutes=180,max_minutes=360,rate=3,overtime_rate=6),dict(available=True,licence='heavy',regular_minutes=180,max_minutes=360,rate=5,overtime_rate=8)],shifts=[dict(start=0,service=15,licence='light'),dict(start=0,service=15,licence='heavy'),dict(start=240,service=15,licence='light'),dict(start=240,service=15,licence='heavy')])
 if case=='02':d['drivers'][1]['available']=False
 if case=='03':d['shifts'][2]['start']=10
 if case=='04':d['shifts'][2]['start']=60
 if case=='05':d['shifts'][0]['licence']='heavy'
 if case=='06':d['drivers'][0]['available']=False;d['drivers'][2]['available']=False
 if case=='07':
  for x in d['drivers']:x['max_minutes']=x['regular_minutes']=60
 if case=='08':d['shifts']=[]
 if case=='09':d['shifts']=d['shifts'][:1]
 if case=='10':
  for x in d['drivers']:x['regular_minutes']=45;x['overtime_rate']=30
 if case=='11':d['traffic_index']=.95
 if case=='12':d['shifts'][0]['start']=-1
 if case=='13':
  for x in d['drivers']:x['available']=False
 if case=='14':d['shifts'][2]['start']=136;d['rest_minutes']=60
 if case=='15':d['drivers'].append(dict(available=True,licence='heavy',regular_minutes=240,max_minutes=400,rate=2,overtime_rate=4))
 return d

def execute(case,data=None):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=config(case) if data is None else data
 def num(x,lo,hi):
  if type(x) not in (float,int) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid number')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 for k,lo,hi in [('traffic_index',0,1),('distance_km',1,150),('rest_minutes',0,720)]:num(d[k],lo,hi)
 ds,ss=d['drivers'],d['shifts']
 if not isinstance(ds,list) or not 1<=len(ds)<=5 or not isinstance(ss,list) or len(ss)>7:raise ValueError('Use 1–5 drivers and 0–7 shifts')
 for x in ds:
  if not isinstance(x,dict) or set(x)!=set(config('01')['drivers'][0]) or type(x['available']) is not bool or x['licence'] not in ('light','heavy'):raise ValueError('Invalid driver')
  for k in ('regular_minutes','max_minutes'):num(x[k],0,1440)
  for k in ('rate','overtime_rate'):num(x[k],0,1000)
  if x['regular_minutes']>x['max_minutes'] or x['overtime_rate']<x['rate']:raise ValueError('Invalid labour policy')
 for s in ss:
  if not isinstance(s,dict) or set(s)!=set(config('01')['shifts'][0]) or s['licence'] not in ('light','heavy'):raise ValueError('Invalid shift')
  num(s['start'],0,1440);num(s['service'],0,180)
 from WEB_APP import models as ml
 times={}
 for lic in ('light','heavy'):
  a=ml.defaults(1);a.update(distance_km=d['distance_km'],traffic_index=d['traffic_index'],vehicle_type='truck' if lic=='heavy' else 'light_truck',load_fraction=1.)
  t=float(ml.run(1,a)['travel_minutes'])
  if not math.isfinite(t) or t<=0:raise ValueError('Invalid ML prediction')
  times[lic]=t
 n,m=len(ds),len(ss);dur=[math.ceil(2*times[s['licence']]+s['service']) for s in ss];ends=[s['start']+t for s,t in zip(ss,dur)]
 domains=[[i for i,x in enumerate(ds) if x['available'] and (x['licence']=='heavy' or s['licence']=='light') and dur[j]<=x['max_minutes'] and ends[j]<=1440] for j,s in enumerate(ss)]
 def conflict(j,k):return not (ends[j]+d['rest_minutes']<=ss[k]['start'] or ends[k]+d['rest_minutes']<=ss[j]['start'])
 def cost(i,t):x=ds[i];return x['rate']*min(t,x['regular_minutes'])+x['overtime_rate']*max(0,t-x['regular_minutes'])
 loads=[0]*n;assigned=[[] for _ in ds];best=math.inf;sol=None;nodes=0;pruned=0
 def search(todo,value):
  nonlocal best,sol,nodes,pruned
  nodes+=1
  if value>=best-1e-9:pruned+=1;return
  if not todo:best=value;sol=[x[:] for x in assigned];return
  valid={j:[i for i in domains[j] if loads[i]+dur[j]<=ds[i]['max_minutes'] and all(not conflict(j,k) for k in assigned[i])] for j in todo}
  j=min(todo,key=lambda j:(len(valid[j]),j))
  if not valid[j]:pruned+=1;return
  for i in sorted(valid[j],key=lambda i:(cost(i,loads[i]+dur[j])-cost(i,loads[i]),i)):
   delta=cost(i,loads[i]+dur[j])-cost(i,loads[i]);loads[i]+=dur[j];assigned[i].append(j)
   search([k for k in todo if k!=j],value+delta)
   assigned[i].pop();loads[i]-=dur[j]
 search(list(range(m)),0.)
 # Independent MILP: binary assignment, continuous overtime. No reuse of CP search decisions.
 oracle=0. if m==0 else None; solver_status=0
 if m:
  size=n*m+n;obj=np.array([ds[i]['rate']*dur[j] for i in range(n) for j in range(m)]+[x['overtime_rate']-x['rate'] for x in ds]);upper=np.array([int(i in domains[j]) for i in range(n) for j in range(m)]+[x['max_minutes'] for x in ds]);rows=[];lo=[];hi=[]
  def row(coeff,l,h):
   a=np.zeros(size)
   for k,v in coeff.items():a[k]=v
   rows.append(a);lo.append(l);hi.append(h)
  for j in range(m):row({i*m+j:1 for i in range(n)},1,1)
  for i,x in enumerate(ds):
   coeff={i*m+j:dur[j] for j in range(m)};row(coeff,0,x['max_minutes']);row(coeff|{n*m+i:-1},-np.inf,x['regular_minutes'])
   for j in range(m):
    for k in range(j+1,m):
     if conflict(j,k):row({i*m+j:1,i*m+k:1},0,1)
  r=milp(obj,integrality=np.r_[np.ones(n*m),np.zeros(n)],bounds=Bounds(np.zeros(size),upper),constraints=LinearConstraint(np.array(rows),lo,hi),options={'time_limit':10,'mip_rel_gap':0.});solver_status=int(r.status)
  if r.success:oracle=float(r.fun)
  elif r.status!=2:raise RuntimeError('Reference solver did not finish')
 base=dict(predicted_one_way_minutes=times,shift_minutes=dur,search_nodes=nodes,pruned_nodes=pruned,reference_cost=oracle,reference_solver_status=solver_status)
 if sol is None:
  if oracle is not None:raise RuntimeError('Feasibility mismatch')
  return dict(base,status='INFEASIBLE',certificate=True)
 cert=sorted(j for a in sol for j in a)==list(range(m)) and all(all(i in domains[j] for j in a) and sum(dur[j] for j in a)<=ds[i]['max_minutes'] and all(not conflict(j,k) for z,j in enumerate(a) for k in a[z+1:]) for i,a in enumerate(sol)) and oracle is not None and math.isclose(best,oracle,abs_tol=1e-6)
 if not cert:raise RuntimeError('Verification mismatch')
 allocation=[dict(driver=i+1,shifts=[j+1 for j in sorted(a,key=lambda j:ss[j]['start'])],minutes=sum(dur[j] for j in a),overtime=max(0,sum(dur[j] for j in a)-ds[i]['regular_minutes']),cost=cost(i,sum(dur[j] for j in a))) for i,a in enumerate(sol)]
 return dict(base,status='OPTIMAL_REVIEW',total_cost=best,allocation=allocation,certificate=cert,drivers_used=sum(bool(a) for a in sol),shifts_covered=m)
