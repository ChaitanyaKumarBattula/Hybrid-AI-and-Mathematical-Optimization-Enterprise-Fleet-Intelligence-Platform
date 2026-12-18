"""Bounded exact epsilon-constraint search for independent shipment transport alternatives."""
from itertools import product
import math
import numpy as np
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal trade-offs','High fuel price','Peak traffic','Express unavailable','Tight aggregate time budget','Tight carbon budget','Impossible budget','Single shipment','Empty demand','All alternatives unavailable','Zero fuel price','Equal alternatives','Invalid distance','Zero emission factor','Expanded shipment set']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 def options(scale):
  return [dict(id='economy',distance=30*scale,traffic=.75,vehicle_type='light_truck',fee=60,emission_factor=2.68,available=True),dict(id='express',distance=18*scale,traffic=.05,vehicle_type='light_truck',fee=950,emission_factor=2.68,available=True),dict(id='low_carbon',distance=25*scale,traffic=.85,vehicle_type='truck',fee=350,emission_factor=1.4,available=True)]
 d=dict(shipments=[dict(id='J'+str(i+1),options=options(s)) for i,s in enumerate([1,1.2,.8])],fuel_price=90,time_limit=None,carbon_limit=None)
 if case=='02':d['fuel_price']=180
 if case=='03':
  for j in d['shipments']:
   for o in j['options']:o['traffic']=.95
 if case=='04':
  for j in d['shipments']:j['options'][1]['available']=False
 if case=='05':d['time_limit']=225
 if case=='06':d['carbon_limit']=65
 if case=='07':d['time_limit']=1
 if case=='08':d['shipments']=d['shipments'][:1]
 if case=='09':d['shipments']=[]
 if case=='10':
  for o in d['shipments'][0]['options']:o['available']=False
 if case=='11':d['fuel_price']=0
 if case=='12':
  for j in d['shipments']:j['options'][1]=dict(j['options'][0],id='express')
 if case=='13':d['shipments'][0]['options'][0]['distance']=-1
 if case=='14':
  for j in d['shipments']:
   for o in j['options']:o['emission_factor']=0
 if case=='15':d['shipments'].append(dict(id='J4',options=options(1.1)))
 return d

def execute(case,d=None):
 config(case);d=config(case) if d is None else d
 def num(x,lo,hi):
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid numerical input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 num(d['fuel_price'],0,500)
 for k in ('time_limit','carbon_limit'):
  if d[k] is not None:num(d[k],0,100000)
 js=d['shipments']
 if not isinstance(js,list) or len(js)>5:raise ValueError('Maximum five shipments')
 seen=set()
 for j in js:
  if not isinstance(j,dict) or set(j)!={'id','options'} or not isinstance(j['id'],str) or not j['id'] or j['id'] in seen:raise ValueError('Invalid shipment ID')
  seen.add(j['id']);opts=j['options'];ids=set()
  if not isinstance(opts,list) or not 1<=len(opts)<=3:raise ValueError('One to three alternatives required')
  for o in opts:
   if not isinstance(o,dict) or set(o)!=set(config('01')['shipments'][0]['options'][0]):raise ValueError('Invalid alternative fields')
   if not isinstance(o['id'],str) or not o['id'] or o['id'] in ids:raise ValueError('Invalid alternative ID')
   ids.add(o['id']);num(o['distance'],1,500);num(o['traffic'],0,1);num(o['fee'],0,100000);num(o['emission_factor'],0,10)
   if o['vehicle_type'] not in ('light_truck','truck') or type(o['available']) is not bool:raise ValueError('Invalid alternative')
 from WEB_APP import models as ml
 import pandas as pd
 rows=[];cache={}
 for j in js:
  group=[]
  for o in j['options']:
   if not o['available']:continue
   key=(o['distance'],o['traffic'],o['vehicle_type'])
   if key not in cache:
    features=dict(distance_km=key[0],traffic_index=key[1],vehicle_type=key[2],load_fraction=1.)
    a=ml.defaults(1);a.update(features);b=ml.defaults(4);b.update(features)
    cache[key]=(float(ml.artifact(1).predict(pd.DataFrame([ml.validate(1,a)]))[0]),float(ml.artifact(4).predict(pd.DataFrame([ml.validate(4,b)]))[0]))
   t,f=cache[key]
   if not math.isfinite(t) or t<=0 or not math.isfinite(f) or f<0:raise ValueError('Invalid prediction')
   group.append(dict(shipment=j['id'],alternative=o['id'],minutes=t,fuel=f,cost=o['fee']+f*d['fuel_price'],carbon=f*o['emission_factor']))
  rows.append(group)
 plans=[]
 for choices in product(*rows):
  # Fixed precision defines exact objective comparison in the discrete model.
  obj=tuple(round(sum(o[k] for o in choices),6) for k in ('cost','minutes','carbon'))
  if d['time_limit'] is not None and obj[1]>d['time_limit']:continue
  if d['carbon_limit'] is not None and obj[2]>d['carbon_limit']:continue
  plans.append((obj,list(choices)))
 if not plans:return dict(status='INFEASIBLE',certificate=True,frontier=[],feasible_count=0,epsilon_runs=0)
 vals=np.array([p[0] for p in plans]);indices=set();runs=0
 # Every attainable pair of epsilon bounds suffices; use lexicographic tie breaking.
 for t,c in sorted(set((p[0][1],p[0][2]) for p in plans)):
  candidates=np.flatnonzero((vals[:,1]<=t)&(vals[:,2]<=c));runs+=1
  indices.add(min(candidates,key=lambda i:tuple(vals[i])))
 found={plans[i][0] for i in indices}
 # Independent pairwise dominance test, does not use epsilon selection.
 unique=set(p[0] for p in plans)
 ref={a for a in unique if not any(b!=a and all(x<=y for x,y in zip(b,a)) for b in unique)}
 if found!=ref:raise RuntimeError('Pareto verification mismatch')
 frontier=[dict(cost=a[0],minutes=a[1],carbon=a[2],allocation=next(p[1] for p in plans if p[0]==a)) for a in sorted(found)]
 return dict(status='PARETO_REVIEW',certificate=True,frontier=frontier,feasible_count=len(plans),epsilon_runs=runs,reference_count=len(ref),alternatives=rows)
