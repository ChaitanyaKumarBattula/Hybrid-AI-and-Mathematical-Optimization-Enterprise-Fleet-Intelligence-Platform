"""Exact two-resource 0/1 cargo selection with mandatory shipments."""
import math
from itertools import product
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal cargo','Tight weight','Tight volume','Mandatory shipment','Mandatory overload','Zero capacities','Empty catalogue','Single shipment','High-value bulky item','Unavailable shipment','Equal values','Greedy counterexample','Invalid weight','Fractional volume','Expanded catalogue']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d={'weight_capacity':10,'volume_capacity':10,'items':[dict(id=i,weight=w,volume=v,value=p,mandatory=False,available=True) for i,w,v,p in [('J1',6,3,90),('J2',4,6,80),('J3',3,4,65),('J4',2,2,45),('J5',5,5,100)]]}
 a=d['items']
 if case=='02':d['weight_capacity']=5
 if case=='03':d['volume_capacity']=5
 if case=='04':a[0]['mandatory']=True
 if case=='05':a[0]['mandatory']=a[4]['mandatory']=True
 if case=='06':d['weight_capacity']=d['volume_capacity']=0
 if case=='07':d['items']=[]
 if case=='08':d['items']=a[:1]
 if case=='09':a[4].update(value=200,volume=10)
 if case=='10':a[4]['available']=False
 if case=='11':
  for x in a:x['value']=50
 if case=='12':d.update(weight_capacity=10,volume_capacity=10,items=[dict(id=i,weight=w,volume=w,value=p,mandatory=False,available=True) for i,w,p in [('A',6,13),('B',5,10),('C',5,10)]])
 if case=='13':a[0]['weight']=-1
 if case=='14':a[1]['volume']=5.5;d['volume_capacity']=9.5
 if case=='15':a.extend(dict(id=f'J{i}',weight=1+(i%4),volume=1+(i%3),value=20+i*5,mandatory=False,available=True) for i in range(6,13))
 return d

def validate(d):
 def num(x,lo,hi):
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid numerical input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 for k in ('weight_capacity','volume_capacity'):num(d[k],0,10000)
 if not isinstance(d['items'],list) or len(d['items'])>16:raise ValueError('Up to 16 shipments supported')
 seen=set()
 for a in d['items']:
  if not isinstance(a,dict) or set(a)!=set(config('01')['items'][0]):raise ValueError('Invalid item fields')
  if not isinstance(a['id'],str) or not a['id'] or len(a['id'])>32 or a['id'] in seen:raise ValueError('Invalid or duplicate shipment ID')
  seen.add(a['id']);num(a['weight'],.0001,10000);num(a['volume'],.0001,10000);num(a['value'],0,1000000)
  if type(a['mandatory']) is not bool or type(a['available']) is not bool:raise ValueError('Flags must be Boolean')

def reference(d):
 best=None;count=0
 for bits in product((0,1),repeat=len(d['items'])):
  selected=[a for a,b in zip(d['items'],bits) if b]
  if any(a['mandatory'] and not b or b and not a['available'] for a,b in zip(d['items'],bits)):continue
  if sum(a['weight'] for a in selected)>d['weight_capacity']+1e-7 or sum(a['volume'] for a in selected)>d['volume_capacity']+1e-7:continue
  count+=1;v=sum(a['value'] for a in selected)
  if best is None or v>best:best=v
 return best,count

def execute(case,data=None):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=config(case) if data is None else data;validate(d);a=d['items'];ref,count=reference(d)
 base={'reference_value':ref,'reference_feasible_subsets':count,'certificate':False}
 if any(x['mandatory'] and not x['available'] for x in a):return dict(base,status='INFEASIBLE',certificate=ref is None,reason='Mandatory shipment unavailable')
 if not a:return dict(base,status='OPTIMAL_REVIEW',certificate=ref==0,total_value=0,weight_used=0,volume_used=0,allocation=[],mip_gap=0)
 r=milp(-np.array([x['value'] for x in a],float),integrality=np.ones(len(a)),bounds=Bounds([int(x['mandatory']) for x in a],[int(x['available']) for x in a]),constraints=LinearConstraint([[x['weight'] for x in a],[x['volume'] for x in a]],[-np.inf,-np.inf],[d['weight_capacity'],d['volume_capacity']]),options={'mip_rel_gap':0.0})
 if r.status==2:return dict(base,status='INFEASIBLE',certificate=ref is None)
 if not r.success or r.x is None:return dict(base,status='SOLVER_UNRESOLVED',reason=str(r.message))
 bits=np.rint(r.x).astype(int);chosen=[x for x,b in zip(a,bits) if b];w=sum(x['weight'] for x in chosen);v=sum(x['volume'] for x in chosen);p=sum(x['value'] for x in chosen)
 cert=ref is not None and math.isclose(p,ref,abs_tol=1e-6,rel_tol=1e-10) and w<=d['weight_capacity']+1e-7 and v<=d['volume_capacity']+1e-7 and all((not x['mandatory'] or b) and (not b or x['available']) for x,b in zip(a,bits)) and np.max(np.abs(r.x-bits))<1e-6
 return dict(base,status='OPTIMAL_REVIEW' if cert else 'VERIFICATION_FAILED',certificate=bool(cert),total_value=p,weight_used=w,volume_used=v,allocation=[dict(x,selected=bool(b)) for x,b in zip(a,bits)],mip_gap=float(r.mip_gap or 0))
