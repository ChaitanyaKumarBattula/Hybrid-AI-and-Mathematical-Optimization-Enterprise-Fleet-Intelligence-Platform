"""Integer-capacity minimum-cost transshipment via successive shortest residual paths."""
import math
import numpy as np
from scipy.optimize import linprog
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal distribution','Surplus supply','Insufficient supply','Hub lane closed','Customer isolated','Bottleneck capacity','Tariff increase','Demand redistribution','Supplier outage','Zero demand','Equal tariffs','Residual rerouting','Invalid tariff','ML fuel surcharge','Higher fuel price']))
def config(case):
 if case not in dict(CASES): raise ValueError('Unknown case')
 d=dict(nodes=['S1','S2','W1','W2','H1','H2','C1','C2'],supply={'S1':8,'S2':7},demand={'C1':7,'C2':6},fuel_price=0,reference_payload=5,lanes=[])
 for a,b,u,c,k in [('S1','W1',8,10,15),('S1','W2',8,22,25),('S2','W1',7,21,24),('S2','W2',7,12,16),('W1','H1',8,15,20),('W1','H2',8,30,35),('W2','H1',7,24,28),('W2','H2',7,14,18),('H1','C1',8,20,20),('H1','C2',8,35,35),('H2','C1',7,32,32),('H2','C2',7,19,19)]:d['lanes'].append(dict(source=a,target=b,capacity=u,tariff=c,distance_km=k))
 if case=='02':d['supply']['S1']=12
 if case=='03':d['supply']={'S1':4,'S2':4}
 if case=='04':d['lanes'][4]['capacity']=0
 if case=='05':d['lanes'][9]['capacity']=d['lanes'][11]['capacity']=0
 if case=='06':d['lanes'][4]['capacity']=3
 if case=='07':d['lanes'][4]['tariff']=60
 if case=='08':d['demand']={'C1':5,'C2':8}
 if case=='09':d['supply']['S1']=0
 if case=='10':d['demand']={'C1':0,'C2':0}
 if case=='11':
  for a in d['lanes']:a['tariff']=10
 if case=='12':
  d.update(nodes=['S1','S2','C1','C2'],supply={'S1':1,'S2':1},demand={'C1':1,'C2':1},lanes=[dict(source=a,target=b,capacity=1,tariff=c,distance_km=10) for a,b,c in [('S1','C1',1),('S1','C2',2),('S2','C1',2),('S2','C2',100)]])
 if case=='13':d['lanes'][0]['tariff']=-1
 if case=='14':d['fuel_price']=90
 if case=='15':d['fuel_price']=120
 return d

def validate(d):
 def number(x,lo,hi,integer=False):
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi or (integer and x!=int(x)):raise ValueError('Invalid numerical input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 nodes=d['nodes'];lanes=d['lanes']
 if not isinstance(nodes,list) or not 2<=len(nodes)<=16 or any(not isinstance(x,str) or not x or len(x)>32 for x in nodes) or len(set(nodes))!=len(nodes):raise ValueError('Use 2–16 unique node names')
 for k in ('supply','demand'):
  if not isinstance(d[k],dict) or not d[k] or not set(d[k])<=set(nodes):raise ValueError('Invalid supply/demand nodes')
  for v in d[k].values():number(v,0,100,True)
 if set(d['supply'])&set(d['demand']):raise ValueError('Supply and demand nodes must be distinct')
 if not isinstance(lanes,list) or len(lanes)>60:raise ValueError('Use up to 60 lanes')
 seen=set()
 for a in lanes:
  if not isinstance(a,dict) or set(a)!=set(config('01')['lanes'][0]):raise ValueError('Invalid lane fields')
  u,v=a['source'],a['target']
  if not isinstance(u,str) or not isinstance(v,str) or u not in nodes or v not in nodes or u==v or (u,v) in seen:raise ValueError('Invalid or duplicate directed lane')
  seen.add((u,v));number(a['capacity'],0,100,True);number(a['tariff'],0,100000);number(a['distance_km'],1,150)
 number(d['fuel_price'],0,500);number(d['reference_payload'],.1,50)

def solve(n,edges,source,sink,need):
 # Edge pairs share a reverse index (xor 1). Reverse edges can undo earlier flows.
 residual=[]
 for u,v,cap,c in edges:residual.extend([[u,v,int(cap),c],[v,u,0,-c]])
 sent=0;augmentations=[];reverse_uses=0
 while sent<need:
  dist=[math.inf]*n;dist[source]=0.;prev=[None]*n
  for _ in range(n-1):
   changed=False
   for j,(u,v,cap,c) in enumerate(residual):
    if cap>0 and dist[u]+c<dist[v]-1e-9:dist[v]=dist[u]+c;prev[v]=j;changed=True
   if not changed:break
  if prev[sink] is None:break
  path=[];v=sink;visited=set()
  while v!=source:
   if v in visited or prev[v] is None:raise RuntimeError('Invalid residual path')
   visited.add(v);j=prev[v];path.append(j);v=residual[j][0]
  amount=min(need-sent,*(residual[j][2] for j in path));sent+=amount
  for j in path:residual[j][2]-=amount;residual[j^1][2]+=amount
  reverse_uses+=sum(j%2 for j in path)
  augmentations.append(dict(amount=amount,path_cost=dist[sink],reverse_arcs=sum(j%2 for j in path)))
 return sent,np.array([residual[2*j+1][2] for j in range(len(edges))],float),augmentations,reverse_uses

def execute(case,data=None):
 config(case);d=config(case) if data is None else data;validate(d)
 names=d['nodes'];n=len(names);idx={k:i for i,k in enumerate(names)};edges=[];costs=[];fuel=[]
 for a in d['lanes']:
  f=0.
  if d['fuel_price']:
   from WEB_APP import models as ml
   x=ml.defaults(4);x.update(distance_km=a['distance_km']);f=float(ml.run(4,x)['fuel_litres'])
   if not math.isfinite(f) or f<0:raise ValueError('Invalid fuel prediction')
  c=a['tariff']+f*d['fuel_price']/d['reference_payload'];costs.append(c);fuel.append(f);edges.append((idx[a['source']],idx[a['target']],a['capacity'],c))
 for k,v in d['supply'].items():edges.append((n,idx[k],v,0.))
 for k,v in d['demand'].items():edges.append((idx[k],n+1,v,0.))
 need=int(sum(d['demand'].values()));sent,x,steps,reverse=solve(n+2,edges,n,n+1,need)
 # Independent LP on original augmented arcs, equality node balances and bounds.
 A=np.zeros((n+2,len(edges)));c=np.array([e[3] for e in edges]);caps=np.array([e[2] for e in edges]);b=np.zeros(n+2);b[n]=need;b[n+1]=-need
 for j,(u,v,_,_) in enumerate(edges):A[u,j]=1;A[v,j]=-1
 r=linprog(c,A_eq=A,b_eq=b,bounds=[(0,v) for v in caps],method='highs')
 base=dict(required_tonnes=need,delivered_tonnes=sent,augmentations=steps,reverse_arc_uses=reverse,reference_solver_status=int(r.status))
 if sent!=need:
  if r.status!=2:raise RuntimeError('Infeasibility reference mismatch')
  return dict(base,status='INFEASIBLE',certificate=True,reference_cost=None)
 value=float(c@x);cert=bool(r.success and np.allclose(A@x,b,atol=1e-7,rtol=0) and np.all(x>=0) and np.all(x<=caps) and math.isclose(value,r.fun,rel_tol=1e-8,abs_tol=1e-6))
 if not cert:raise RuntimeError('Independent verification mismatch')
 return dict(base,status='OPTIMAL_REVIEW',total_cost=value,reference_cost=float(r.fun),certificate=cert,allocation=[dict(source=a['source'],target=a['target'],tonnes=int(x[j]),capacity=a['capacity'],unit_cost=costs[j],predicted_reference_trip_litres=fuel[j],cost=float(x[j]*costs[j])) for j,a in enumerate(d['lanes'])],node_balance=dict(zip(names,(A@x)[:n].tolist())))
