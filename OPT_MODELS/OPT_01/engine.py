"""Continuous transportation LP, with independently checked primal/dual certificate."""
import math
import numpy as np
from scipy.optimize import linprog
from itertools import product
CASES=[('01','Normal distribution'),('02','Surplus supply'),('03','Insufficient supply'),('04','Lane closure'),('05','Isolated customer'),('06','Lane capacity restriction'),('07','Tariff increase'),('08','Demand shift'),('09','Depot outage'),('10','Zero demand'),('11','Equal tariffs'),('12','Fractional tonnes'),('13','Negative tariff (invalid)'),('14','Fuel surcharge enabled'),('15','Fuel price increase')]
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=dict(supply=[8,7],demand=[4,5,6],tariff=[[120,180,250],[210,140,160]],capacity=[[8,8,8],[7,7,7]],fuel_price=0.,reference_payload=4.,distance=[[25,40,65],[55,30,45]])
 if case=='02':d['supply']=[10,10]
 if case=='03':d['supply']=[5,5]
 if case=='04':d['capacity'][0][0]=0
 if case=='05':d['capacity'][0][2]=d['capacity'][1][2]=0
 if case=='06':d['capacity'][1][2]=2
 if case=='07':d['tariff'][0][0]=400
 if case=='08':d['demand']=[6,3,6]
 if case=='09':d['supply'][0]=0
 if case=='10':d['demand']=[0,0,0]
 if case=='11':d['tariff']=[[100]*3,[100]*3]
 if case=='12':d['demand']=[4.5,4.5,6]
 if case=='13':d['tariff'][0][0]=-1
 if case=='14':d['fuel_price']=90.
 if case=='15':d['fuel_price']=120.
 return d

def validate(d):
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 def num(v,lo,hi):
  if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid numeric input')
 for k in ('supply','demand'):
  if not isinstance(d[k],list) or not 1<=len(d[k])<=8:raise ValueError('Use 1–8 depots and customers')
  for v in d[k]:num(v,0,10000)
 m,n=len(d['supply']),len(d['demand'])
 for k in ('tariff','capacity','distance'):
  if not isinstance(d[k],list) or len(d[k])!=m:raise ValueError('Matrix row mismatch')
  for row in d[k]:
   if not isinstance(row,list) or len(row)!=n:raise ValueError('Matrix column mismatch')
   for v in row:num(v,1 if k=='distance' else 0,150 if k=='distance' else 1000000)
 num(d['fuel_price'],0,500);num(d['reference_payload'],.1,50)

def execute(case,d):
 config(case);validate(d)
 s=np.array(d['supply'],float);q=np.array(d['demand'],float);u=np.array(d['capacity'],float);c=np.array(d['tariff'],float);m,n=c.shape
 fuel=np.zeros_like(c)
 if d['fuel_price']:
  from WEB_APP import models as ml
  for i,j in product(range(m),range(n)):
   x=ml.defaults(4);x.update(distance_km=d['distance'][i][j]);f=ml.run(4,x)['fuel_litres']
   if not math.isfinite(f) or f<0:raise ValueError('Invalid fuel prediction')
   fuel[i,j]=f
  c=c+fuel*d['fuel_price']/d['reference_payload']
 A=np.repeat(np.eye(m),n,axis=1);B=np.tile(np.eye(n),(1,m));r=linprog(c.ravel(),A_ub=A,b_ub=s,A_eq=B,b_eq=q,bounds=list(zip(np.zeros(m*n),u.ravel())),method='highs')
 base=dict(unit_cost=c.tolist(),predicted_reference_trip_litres=fuel.tolist(),solver_status=int(r.status),solver_message=r.message)
 if not r.success:return dict(base,status='INFEASIBLE' if r.status==2 else 'SOLVER_REVIEW')
 x=r.x.reshape(m,n);a=r.ineqlin.marginals;b=r.eqlin.marginals;z=r.upper.marginals.reshape(m,n)
 dual=float(s@a+q@b+np.sum(u*z));gap=float(r.fun-dual)
 cert=bool(np.all(x>=-1e-7) and np.all(x<=u+1e-7) and np.all(x.sum(1)<=s+1e-7) and np.allclose(x.sum(0),q,atol=1e-7,rtol=0) and np.all(a<=1e-7) and np.all(z<=1e-7) and np.all(a[:,None]+b[None,:]+z<=c+1e-7) and abs(gap)<=1e-6*max(1,abs(r.fun)))
 if not cert:raise RuntimeError('Certificate failed')
 # Independent enumeration on small integral 2-depot instances. Integrality follows from transportation network structure.
 oracle=None
 if m==2 and n<=5 and all(float(v).is_integer() for v in list(s)+list(q)+list(u.ravel())) and np.prod(q+1)<=100000:
  vals=[]
  for row in product(*(range(int(v)+1) for v in q)):
   y=np.array([row,q-np.array(row)])
   if np.all(y<=u) and np.all(y.sum(1)<=s):vals.append(float(np.sum(y*c)))
  oracle=min(vals) if vals else None
  if oracle is None or not math.isclose(oracle,r.fun,rel_tol=1e-8,abs_tol=1e-6):raise RuntimeError('Enumeration mismatch')
 return dict(base,status='OPTIMAL_REVIEW',allocation=x.tolist(),total_cost=float(r.fun),unused_supply=(s-x.sum(1)).tolist(),fulfilled_demand=x.sum(0).tolist(),supply_shadow_price=a.tolist(),demand_shadow_price=b.tolist(),lane_shadow_price=z.tolist(),dual_objective=dual,duality_gap=gap,certificate=cert,enumeration_cost=oracle)
