"""Exact bounded CVRP via feasible route enumeration and set partitioning MILP."""
import math
from itertools import permutations
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal distribution','Higher demand','Vehicle unavailable','Directed lane closure','Peak traffic','Short shifts','Oversized customer demand','Isolated customer','Zero fuel price','Single customer','Empty customer list','Extra vehicle','Invalid demand','Equal vehicle capacities','Six customers']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=dict(customers=[dict(x=5,y=2,demand=2,service=5),dict(x=8,y=4,demand=3,service=5),dict(x=4,y=9,demand=2,service=5),dict(x=9,y=10,demand=3,service=5)],vehicles=[dict(capacity=5,shift=480,available=True,vehicle_type='light_truck'),dict(capacity=6,shift=480,available=True,vehicle_type='truck')],traffic_index=.3,fuel_price=90,km_cost=12,closed=[])
 if case=='02':d['customers'][0]['demand']=3
 if case=='03':d['vehicles'][1]['available']=False
 if case=='04':d['closed']=[[0,1]]
 if case=='05':d['traffic_index']=.95
 if case=='06':d['vehicles'][0]['shift']=d['vehicles'][1]['shift']=10
 if case=='07':d['customers'][0]['demand']=20
 if case=='08':d['closed']=[[i,1] for i in range(5) if i!=1]
 if case=='09':d['fuel_price']=0
 if case=='10':d['customers']=d['customers'][:1]
 if case=='11':d['customers']=[]
 if case=='12':d['vehicles'].append(dict(capacity=5,shift=480,available=True,vehicle_type='light_truck'))
 if case=='13':d['customers'][0]['demand']=-1
 if case=='14':d['vehicles'][1]['capacity']=5
 if case=='15':d['customers'] += [dict(x=2,y=6,demand=1,service=5),dict(x=11,y=3,demand=1,service=5)];d['vehicles'].append(dict(capacity=5,shift=480,available=True,vehicle_type='light_truck'))
 return d

def execute(case,d):
 config(case)
 def num(v,lo,hi):
  if type(v) not in (float,int) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid numeric input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 cs,vs=d['customers'],d['vehicles']
 if not isinstance(cs,list) or len(cs)>6 or not isinstance(vs,list) or not 1<=len(vs)<=4:raise ValueError('Maximum six customers and four vehicles')
 for k,lo,hi in [('traffic_index',0,1),('fuel_price',0,500),('km_cost',0,1000)]:num(d[k],lo,hi)
 for c in cs:
  if not isinstance(c,dict) or set(c)!=set(config('01')['customers'][0]):raise ValueError('Invalid customer fields')
  for k,lo,hi in [('x',-50,50),('y',-50,50),('demand',.01,50),('service',0,180)]:num(c[k],lo,hi)
 for v in vs:
  if not isinstance(v,dict) or set(v)!=set(config('01')['vehicles'][0]):raise ValueError('Invalid vehicle fields')
  num(v['capacity'],.01,50);num(v['shift'],0,1440)
  if type(v['available']) is not bool or v['vehicle_type'] not in ('light_truck','truck'):raise ValueError('Invalid vehicle')
 n=len(cs);closed=d['closed']
 if not isinstance(closed,list) or any(not isinstance(a,list) or len(a)!=2 or any(type(i) is not int or not 0<=i<=n for i in a) or a[0]==a[1] for a in closed):raise ValueError('Invalid directed closure')
 if not n:return dict(status='OPTIMAL_REVIEW',total_cost=0.,allocation=[],certificate=True,enumeration_cost=0.,mip_gap=0.,total_minutes=0.,total_fuel=0.,route_count=0)
 from WEB_APP import models as ml
 import pandas as pd
 cache={}
 pts=[(0,0)]+[(c['x'],c['y']) for c in cs];blocked=set(map(tuple,closed));routes=[];matrices=[]
 for vi,v in enumerate(vs):
  mat={};matrices.append(mat)
  if not v['available']:continue
  for i in range(n+1):
   for j in range(n+1):
    if i==j or (i,j) in blocked:continue
    dist=max(1.,math.dist(pts[i],pts[j]));x=dict(distance_km=dist,traffic_index=d['traffic_index'],vehicle_type=v['vehicle_type'],load_fraction=1.)
    a=ml.defaults(1);a.update(x);b=ml.defaults(4);b.update(x)
    key=(dist,v['vehicle_type'])
    if key not in cache:
     cache[key]=(float(ml.artifact(1).predict(pd.DataFrame([ml.validate(1,a)]))[0]),float(ml.artifact(4).predict(pd.DataFrame([ml.validate(4,b)]))[0]))
    t,f=cache[key]
    if not math.isfinite(t) or t<=0 or not math.isfinite(f) or f<0:raise ValueError('Invalid prediction')
    mat[i,j]=(t,f,dist)
  for k in range(1,n+1):
   for p in permutations(range(1,n+1),k):
    demand=sum(cs[i-1]['demand'] for i in p)
    if demand>v['capacity']+1e-8:continue
    tour=(0,*p,0);edges=list(zip(tour,tour[1:]))
    if any(e not in mat for e in edges):continue
    t=sum(mat[e][0] for e in edges)+sum(cs[i-1]['service'] for i in p)
    if t>v['shift']+1e-8:continue
    f=sum(mat[e][1] for e in edges);km=sum(mat[e][2] for e in edges)
    routes.append(dict(vehicle=vi+1,route=list(tour),mask=sum(1<<(i-1) for i in p),capacity_tonnes=demand,minutes=t,fuel_litres=f,distance_km=km,cost=f*d['fuel_price']+km*d['km_cost']))
 # Independent subset dynamic programming over vehicle choices, no MILP solver.
 dp={0:0.}
 for vi in range(1,len(vs)+1):
  nxt=dict(dp)
  for r in routes:
   if r['vehicle']!=vi:continue
   for mask,cost in dp.items():
    if mask&r['mask']:continue
    key=mask|r['mask'];nxt[key]=min(nxt.get(key,math.inf),cost+r['cost'])
  dp=nxt
 oracle=dp.get((1<<n)-1)
 if not routes:return dict(status='INFEASIBLE',enumeration_cost=None,route_count=0)
 A=np.array([[int(bool(r['mask']&(1<<i))) for r in routes] for i in range(n)]+[[int(r['vehicle']==v+1) for r in routes] for v in range(len(vs))])
 result=milp(np.array([r['cost'] for r in routes]),integrality=np.ones(len(routes)),bounds=Bounds(0,1),constraints=LinearConstraint(A,np.r_[np.ones(n),np.zeros(len(vs))],np.ones(n+len(vs))),options={'time_limit':15,'mip_rel_gap':0.})
 if not result.success:
  if result.status==2 and oracle is not None:raise RuntimeError('Solver disagrees with reference')
  return dict(status='INFEASIBLE' if result.status==2 else 'SOLVER_REVIEW',enumeration_cost=oracle,route_count=len(routes),solver_message=result.message)
 selected=[r for r,x in zip(routes,result.x) if x>.5];cost=sum(r['cost'] for r in selected)
 visits=[i for r in selected for i in r['route'][1:-1]]
 cert=sorted(visits)==list(range(1,n+1)) and len({r['vehicle'] for r in selected})==len(selected) and all(r['capacity_tonnes']<=vs[r['vehicle']-1]['capacity']+1e-8 and r['minutes']<=vs[r['vehicle']-1]['shift']+1e-8 and not any(e in blocked for e in zip(r['route'],r['route'][1:])) for r in selected) and oracle is not None and math.isclose(cost,oracle,rel_tol=1e-8,abs_tol=1e-6) and math.isclose(cost,result.fun,rel_tol=1e-8,abs_tol=1e-6)
 if not cert:raise RuntimeError('Verification mismatch')
 return dict(status='OPTIMAL_REVIEW',total_cost=cost,allocation=selected,certificate=bool(cert),enumeration_cost=oracle,mip_gap=float(result.mip_gap),total_minutes=sum(r['minutes'] for r in selected),total_fuel=sum(r['fuel_litres'] for r in selected),route_count=len(routes))
