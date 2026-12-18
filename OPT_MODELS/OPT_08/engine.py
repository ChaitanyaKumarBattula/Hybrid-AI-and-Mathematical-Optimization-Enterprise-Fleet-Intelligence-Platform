"""Bounded single-source capacitated facility location; exact MILP and enumeration."""
import math
from itertools import product
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
CASES=list(zip([f'{i:02}' for i in range(1,16)],['Normal network','Higher demand','Depot closed','Capacity shortage','High opening cost','Mandatory depot','Mandatory closed depot','Customer lane blocked','Isolated customer','Zero customers','Single customer','Equal assignment tariffs','Invalid capacity','Fractional demand','Expanded network']))
def config(case):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d={'facilities':[dict(id=i,capacity=c,fixed_cost=f,available=True,mandatory=False) for i,c,f in [('D1',8,100),('D2',7,120),('D3',15,250)]],'customers':[dict(id=i,demand=q) for i,q in [('C1',4),('C2',3),('C3',5)]],'unit_costs':[[10,12,35],[30,15,10],[18,18,18]]}
 f=d['facilities'];c=d['customers'];a=d['unit_costs']
 if case=='02':c[0]['demand']=6
 if case=='03':f[0]['available']=False
 if case=='04':
  for x in f:x['capacity']=3
 if case=='05':f[0]['fixed_cost']=500
 if case=='06':f[2]['mandatory']=True
 if case=='07':f[2].update(mandatory=True,available=False)
 if case=='08':a[0][0]=None
 if case=='09':
  for row in a:row[0]=None
 if case=='10':d['customers']=[];d['unit_costs']=[[] for _ in f]
 if case=='11':d['customers']=c[:1];d['unit_costs']=[row[:1] for row in a]
 if case=='12':d['unit_costs']=[[10]*len(c) for _ in f]
 if case=='13':f[0]['capacity']=-1
 if case=='14':c[0]['demand']=4.5
 if case=='15':
  f.append(dict(id='D4',capacity=10,fixed_cost=140,available=True,mandatory=False));c.extend([dict(id='C4',demand=2),dict(id='C5',demand=3),dict(id='C6',demand=2)])
  d['unit_costs']=[[10,12,35,20,30,15],[30,15,10,12,20,30],[18,18,18,18,18,18],[15,25,20,10,8,10]]
 return d

def validate(d):
 def num(x,lo,hi):
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid numerical input')
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 f,c,a=d['facilities'],d['customers'],d['unit_costs']
 if not isinstance(f,list) or not 1<=len(f)<=4 or not isinstance(c,list) or len(c)>6:raise ValueError('1–4 facilities and up to 6 customers supported')
 for items,fields in [(f,config('01')['facilities'][0]),(c,config('01')['customers'][0])]:
  seen=set()
  for x in items:
   if not isinstance(x,dict) or set(x)!=set(fields):raise ValueError('Invalid record fields')
   if not isinstance(x['id'],str) or not x['id'] or len(x['id'])>32 or x['id'] in seen:raise ValueError('Invalid or duplicate identifier')
   seen.add(x['id'])
 for x in f:
  num(x['capacity'],0,10000);num(x['fixed_cost'],0,1000000)
  if type(x['available']) is not bool or type(x['mandatory']) is not bool:raise ValueError('Flags must be Boolean')
 for x in c:num(x['demand'],.0001,10000)
 if not isinstance(a,list) or len(a)!=len(f):raise ValueError('Invalid cost matrix')
 for row in a:
  if not isinstance(row,list) or len(row)!=len(c):raise ValueError('Invalid cost matrix')
  for x in row:
   if x is not None:num(x,0,1000000)

def reference(d):
 f,c,a=d['facilities'],d['customers'],d['unit_costs'];best=None;count=0
 for bits in product((0,1),repeat=len(f)):
  if any(x['mandatory'] and not b or b and not x['available'] for x,b in zip(f,bits)):continue
  for assignment in product(range(len(f)),repeat=len(c)):
   loads=[0.]*len(f);cost=sum(x['fixed_cost'] for x,b in zip(f,bits) if b)
   for j,i in enumerate(assignment):
    if not bits[i] or a[i][j] is None:break
    loads[i]+=c[j]['demand'];cost+=a[i][j]*c[j]['demand']
   else:
    if any(q>x['capacity']+1e-7 for q,x in zip(loads,f)):continue
    count+=1;best=cost if best is None else min(best,cost)
 return best,count

def execute(case,data=None):
 if case not in dict(CASES):raise ValueError('Unknown case')
 d=config(case) if data is None else data;validate(d);f,c,a=d['facilities'],d['customers'],d['unit_costs'];m,n=len(f),len(c);ref,count=reference(d)
 base={'reference_cost':ref,'reference_feasible_plans':count,'certificate':False}
 if any(x['mandatory'] and not x['available'] for x in f):return dict(base,status='INFEASIBLE',certificate=ref is None)
 N=m+m*n;obj=np.array([x['fixed_cost'] for x in f]+[0 if a[i][j] is None else a[i][j]*c[j]['demand'] for i in range(m) for j in range(n)],float)
 lower=[int(x['mandatory']) for x in f]+[0]*(m*n);upper=[int(x['available']) for x in f]+[int(a[i][j] is not None) for i in range(m) for j in range(n)]
 rows=[];lo=[];hi=[]
 def add(row,l,h):rows.append(row);lo.append(l);hi.append(h)
 for j in range(n):
  row=np.zeros(N);row[m+j::n]=1;add(row,1,1)
 for i in range(m):
  row=np.zeros(N);row[i]=-f[i]['capacity'];row[m+i*n:m+(i+1)*n]=[x['demand'] for x in c];add(row,-np.inf,0)
  for j in range(n):
   row=np.zeros(N);row[i]=-1;row[m+i*n+j]=1;add(row,-np.inf,0)
 r=milp(obj,integrality=np.ones(N),bounds=Bounds(lower,upper),constraints=LinearConstraint(rows,lo,hi),options={'mip_rel_gap':0.0})
 if r.status==2:return dict(base,status='INFEASIBLE',certificate=ref is None)
 if not r.success or r.x is None:return dict(base,status='SOLVER_UNRESOLVED',reason=str(r.message))
 b=np.rint(r.x).astype(int);cost=float(obj@b);allocation=[]
 for i,x in enumerate(f):
  assigned=[c[j]['id'] for j in range(n) if b[m+i*n+j]];load=sum(c[j]['demand'] for j in range(n) if b[m+i*n+j]);allocation.append(dict(x,opened=bool(b[i]),customers=assigned,load=load,distribution_cost=float(sum(obj[m+i*n+j]*b[m+i*n+j] for j in range(n)))))
 lhs=np.array(rows)@b;cert=ref is not None and math.isclose(cost,ref,abs_tol=1e-6,rel_tol=1e-10) and np.all(lhs>=np.array(lo)-1e-7) and np.all(lhs<=np.array(hi)+1e-7) and np.all(b>=lower) and np.all(b<=upper) and np.max(np.abs(r.x-b))<1e-6
 return dict(base,status='OPTIMAL_REVIEW' if cert else 'VERIFICATION_FAILED',certificate=bool(cert),total_cost=cost,opened_count=sum(x['opened'] for x in allocation),allocation=allocation,mip_gap=float(r.mip_gap or 0))
