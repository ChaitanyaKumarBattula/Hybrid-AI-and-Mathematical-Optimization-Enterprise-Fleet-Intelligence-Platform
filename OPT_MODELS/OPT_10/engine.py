"""Two-stage stochastic fleet capacity planning with integer recourse."""
import math
from itertools import product
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
CASES=list(zip([f"{i:02}" for i in range(1,16)],["Normal demand","High demand probability","Low demand probability","Expensive outsourcing","Cheap outsourcing","High reservation cost","No outsourcing","No reserve capacity","Zero demand","Certain high demand","Hard service requirement","Insufficient capacity","Invalid probability","Equal scenario demands","Expanded scenarios"]))
def config(case):
 if case not in dict(CASES): raise ValueError("Unknown case")
 d=dict(reserve_limit=5,truck_capacity=4,reserve_cost=180,dispatch_cost=100,outsource_cost=450,outsource_limit=4,shortage_penalty=500,hard_service=False,scenarios=[dict(demand=4,probability=.25),dict(demand=12,probability=.5),dict(demand=20,probability=.25)])
 if case=="02": d["scenarios"][0]["probability"]=.1;d["scenarios"][2]["probability"]=.4
 if case=="03": d["scenarios"][0]["probability"]=.6;d["scenarios"][1]["probability"]=.3;d["scenarios"][2]["probability"]=.1
 if case=="04":d["outsource_cost"]=900
 if case=="05":d["outsource_cost"]=130
 if case=="06":d["reserve_cost"]=600
 if case=="07":d["outsource_limit"]=0
 if case=="08":d["reserve_limit"]=0
 if case=="09":
  for s in d["scenarios"]:s["demand"]=0
 if case=="10":d["scenarios"]=[dict(demand=20,probability=1)]
 if case=="11":d["hard_service"]=True
 if case=="12":d.update(hard_service=True,reserve_limit=1,outsource_limit=1)
 if case=="13":d["scenarios"][0]["probability"]=.9
 if case=="14":
  for s in d["scenarios"]:s["demand"]=12
 if case=="15":d["scenarios"]=[dict(demand=i*4,probability=.2) for i in range(1,6)]
 return d
def execute(case,d=None):
 config(case);d=config(case) if d is None else d
 if not isinstance(d,dict) or set(d)!=set(config("01")):raise ValueError("Exact input fields required")
 def num(x,lo,hi,integer=False):
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi or (integer and type(x)!=int):raise ValueError("Invalid numerical input")
 for k in ("reserve_limit","outsource_limit"):num(d[k],0,20,True)
 num(d["truck_capacity"],1,100,True)
 for k in ("reserve_cost","dispatch_cost","outsource_cost","shortage_penalty"):num(d[k],0,100000)
 if type(d["hard_service"])!=bool:raise ValueError("Invalid service policy")
 ss=d["scenarios"]
 if not isinstance(ss,list) or not 1<=len(ss)<=8:raise ValueError("One to eight scenarios required")
 for s in ss:
  if not isinstance(s,dict) or set(s)!={"demand","probability"}:raise ValueError("Invalid scenario fields")
  num(s["demand"],0,2000,True);num(s["probability"],0,1)
 if not math.isclose(sum(s["probability"] for s in ss),1,abs_tol=1e-9):raise ValueError("Probabilities must sum to one")
 cap=d["truck_capacity"]; n=1+3*len(ss)
 c=np.zeros(n);c[0]=d["reserve_cost"];ub=[d["reserve_limit"]];A=[];L=[];U=[]
 for i,s in enumerate(ss):
  j=1+3*i
  c[j:j+3]=s["probability"]*np.array([d["dispatch_cost"],d["outsource_cost"],d["shortage_penalty"]])
  ub.extend([d["reserve_limit"],d["outsource_limit"],0 if d["hard_service"] else s["demand"]])
  a=np.zeros(n);a[j]=1;a[0]=-1;A.append(a);L.append(-np.inf);U.append(0)
  a=np.zeros(n);a[j:j+3]=[cap,cap,1];A.append(a);L.append(s["demand"]);U.append(np.inf)
 # Independently enumerate first-stage decisions and scenario recourse.
 candidates=[]
 for reserve in range(d["reserve_limit"]+1):
  rows=[]
  for s in ss:
   options=[]
   for own,out in product(range(reserve+1),range(d["outsource_limit"]+1)):
    short=max(0,s["demand"]-cap*(own+out))
    if short and d["hard_service"]:continue
    cost=own*d["dispatch_cost"]+out*d["outsource_cost"]+short*d["shortage_penalty"]
    options.append((cost,own,out,short))
   if not options:break
   rows.append(min(options))
  if len(rows)==len(ss):
   candidates.append((reserve*d["reserve_cost"]+sum(s["probability"]*r[0] for s,r in zip(ss,rows)),reserve,rows))
 ref=min(candidates) if candidates else None
 res=milp(c,integrality=np.ones(n),bounds=Bounds(np.zeros(n),ub),constraints=LinearConstraint(A,L,U),options={"mip_rel_gap":0,"time_limit":10})
 if res.status==2:return dict(status="INFEASIBLE",certificate=ref is None,reference_cost=None)
 if res.status!=0 or ref is None:return dict(status="SOLVER_REVIEW",certificate=False,solver_status=int(res.status))
 # Return deterministic reference-optimal allocation only after solver objective agreement.
 total,reserve,rows=ref
 return dict(status="OPTIMAL_REVIEW",certificate=bool(math.isclose(res.fun,total,abs_tol=1e-6)),total_cost=total,reserve=reserve,reservation_cost=reserve*d["reserve_cost"],expected_recourse_cost=total-reserve*d["reserve_cost"],reference_cost=total,mip_gap=float(res.mip_gap),allocation=[dict(demand=s["demand"],probability=s["probability"],owned=r[1],outsourced=r[2],shortage=r[3],recourse_cost=r[0]) for s,r in zip(ss,rows)],reservation_alternatives=[dict(reserve=r,cost=v) for v,r,_ in candidates])
