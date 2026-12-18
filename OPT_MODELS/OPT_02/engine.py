"""MILP: select individual vehicles and integer dedicated trips for one freight pool."""
import math
from itertools import product
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal fleet','Higher demand','Low demand','Vehicle unavailable','Short shifts','Insufficient capacity','Zero demand','High fuel price','Peak traffic','Fixed cost increase','Single vehicle','No vehicles available','Invalid demand','Fractional demand','Zero fuel price']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=dict(demand=18, distance_km=35, traffic_index=.3, fuel_price=90, vehicles=[dict(capacity=3,shift=420,fixed_cost=500,trip_cost=180,available=True,vehicle_type='light_truck'),dict(capacity=5,shift=420,fixed_cost=850,trip_cost=250,available=True,vehicle_type='light_truck'),dict(capacity=8,shift=420,fixed_cost=1250,trip_cost=350,available=True,vehicle_type='truck')])
 if case=='02':d['demand']=30
 if case=='03':d['demand']=2
 if case=='04':d['vehicles'][2]['available']=False
 if case=='05':
  for v in d['vehicles']:v['shift']=100
 if case=='06':d['demand']=1000
 if case=='07':d['demand']=0
 if case=='08':d['fuel_price']=160
 if case=='09':d['traffic_index']=.95
 if case=='10':d['vehicles'][2]['fixed_cost']=8000
 if case=='11':d['vehicles']=d['vehicles'][2:];d['demand']=8
 if case=='12':
  for v in d['vehicles']:v['available']=False
 if case=='13':d['demand']=-1
 if case=='14':d['demand']=17.5
 if case=='15':d['fuel_price']=0
 return d

def execute(case,d):
 config(case)
 def num(v,lo,hi):
  if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid numeric input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 for k,lo,hi in [('demand',0,10000),('distance_km',1,150),('traffic_index',0,1),('fuel_price',0,500)]:num(d[k],lo,hi)
 vs=d['vehicles']
 if not isinstance(vs,list) or not 1<=len(vs)<=8:raise ValueError('Use 1–8 individual vehicles')
 from WEB_APP import models as ml
 # Validate every vehicle before inference.
 for v in vs:
  if not isinstance(v,dict) or set(v)!=set(config('01')['vehicles'][0]):raise ValueError('Invalid vehicle fields')
  for k,lo,hi in [('capacity',.1,50),('shift',0,1440),('fixed_cost',0,100000),('trip_cost',0,100000)]:num(v[k],lo,hi)
  if type(v['available']) is not bool or v['vehicle_type'] not in ('light_truck','truck'):raise ValueError('Invalid availability or type')
 n=len(vs);dur=[];fuel=[];limits=[];cost=[]
 for v in vs:
  # Reference round trip: two predictions at same conditions, full-load fraction; conservative approximation.
  x=dict(distance_km=d['distance_km'],traffic_index=d['traffic_index'],vehicle_type=v['vehicle_type'],load_fraction=1.)
  a=ml.defaults(1);a.update(x);b=ml.defaults(4);b.update(x)
  t=2*float(ml.run(1,a)['travel_minutes'])+15;f=2*float(ml.run(4,b)['fuel_litres'])
  if not math.isfinite(t) or t<=0 or not math.isfinite(f) or f<0:raise ValueError('Invalid ML prediction')
  dur.append(t);fuel.append(f);limits.append(min(30,math.floor(v['shift']/t)) if v['available'] else 0);cost.append(v['trip_cost']+f*d['fuel_price'])
 cap=np.array([v['capacity'] for v in vs]);fixed=np.array([v['fixed_cost'] for v in vs]);lim=np.array(limits);cost=np.array(cost)
 # x = [binary activation y, integer trips k]. k <= M*y and y <= k.
 A=np.vstack([np.r_[np.zeros(n),cap],np.c_[-np.diag(lim),np.eye(n)],np.c_[np.eye(n),-np.eye(n)]])
 r=milp(np.r_[fixed,cost],integrality=np.ones(2*n),bounds=Bounds(np.zeros(2*n),np.r_[np.ones(n),lim]),constraints=LinearConstraint(A,np.r_[d['demand'],np.full(2*n,-np.inf)],np.r_[np.inf,np.zeros(2*n)]),options={'time_limit':10,'mip_rel_gap':0.0})
 base=dict(predicted_round_trip_minutes=dur,predicted_round_trip_litres=fuel,max_trips=limits,variable_trip_cost=cost.tolist(),solver_status=int(r.status),solver_message=r.message)
 # Independent exact enumeration, including independent infeasibility check by maximum capacity.
 possible=float(cap@lim)>=d['demand']-1e-8;oracle=None
 if math.prod(k+1 for k in limits)<=100000:
  oracle=min((sum(fixed[i]*(k>0)+cost[i]*k for i,k in enumerate(ks)) for ks in product(*(range(k+1) for k in limits)) if sum(c*k for c,k in zip(cap,ks))>=d['demand']-1e-8),default=None)
 if not r.success:
  if r.status==2 and possible:raise RuntimeError('Unexpected infeasibility')
  return dict(base,status='INFEASIBLE' if r.status==2 else 'SOLVER_REVIEW',enumeration_cost=oracle)
 y=np.rint(r.x[:n]).astype(int);k=np.rint(r.x[n:]).astype(int);total=float(fixed@y+cost@k)
 cert=bool(np.max(np.abs(r.x-np.r_[y,k]))<1e-6 and np.all((y==0)|(y==1)) and np.all(k>=0) and np.all(k<=lim*y) and np.all(y<=k) and cap@k>=d['demand']-1e-7 and math.isclose(total,r.fun,rel_tol=1e-8,abs_tol=1e-6))
 if not cert or (oracle is not None and not math.isclose(oracle,total,rel_tol=1e-8,abs_tol=1e-6)):raise RuntimeError('Verification mismatch')
 return dict(base,status='OPTIMAL_REVIEW',total_cost=total,allocation=[dict(vehicle=i+1,active=int(y[i]),trips=int(k[i]),capacity_tonnes=float(cap[i]*k[i]),minutes=float(dur[i]*k[i]),fuel_litres=float(fuel[i]*k[i])) for i in range(n)],total_capacity=float(cap@k),vehicles_activated=int(y.sum()),total_trips=int(k.sum()),certificate=cert,enumeration_cost=oracle,mip_gap=float(r.mip_gap),dual_bound=float(r.mip_dual_bound),node_count=int(r.mip_node_count))
