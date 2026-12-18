"""Seeded online UCT dispatch planning with stochastic urgent demand and a Bellman oracle."""
import math, random, functools
from WEB_APP import models as ml
CASES=[('01','Normal dispatch','Current routine backlog and uncertain urgent arrivals.'),('02','High future demand','Increase urgent arrival probability.'),('03','No future demand','No new urgent arrivals.'),('04','Peak traffic','Longer predicted vehicle occupancy; anticipate urgent demand.'),('05','Fuel priority','Increase dispatch fuel cost.'),('06','Urgent backlog','Three current urgent shipments.'),('07','No vehicles','No dispatch possible.'),('08','Empty backlog','Consider future arrivals.'),('09','Single vehicle','Limited capacity.'),('10','Short horizon','One decision remaining.'),('11','Invalid distance','Reject invalid model observation.'),('12','Long horizon','Six decision periods.'),('13','Vehicles already busy','Two vehicles return after two slots.'),('14','Older vehicle','Change predicted fuel.'),('15','Demand certainty','Two new urgent jobs each period.')]
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 a=ml.defaults(1); b=ml.defaults(4)
 a.update(distance_km=24.,traffic_index=.3,historical_speed_kph=55.);b['vehicle_age_years']=5
 for k in a:b[k]=a[k]
 d=dict(travel=a,fuel=b,backlog=3,urgent_backlog=0,vehicles=[0,0,0],arrival_probability=.65,arrival_batch=2,horizon=4,slot_minutes=45,waiting_cost=8.,urgent_waiting_cost=50.,fuel_weight=1.,terminal_cost=25.,urgent_terminal_cost=120.,iterations=8000,seed=42)
 if case=='02':d['arrival_probability']=.95
 if case=='03':d['arrival_probability']=0.
 if case=='04':
  for k in ('travel','fuel'):d[k].update(traffic_index=.95,historical_speed_kph=25)
 if case=='05':d['fuel_weight']=8.
 if case=='06':d['urgent_backlog']=3
 if case=='07':d['vehicles']=[]
 if case=='08':d['backlog']=0
 if case=='09':d['vehicles']=[0]
 if case=='10':d['horizon']=1
 if case=='11':d['travel']['distance_km']=-1
 if case=='12':d['horizon']=6
 if case=='13':d['vehicles']=[2,2,0]
 if case=='14':d['fuel']['vehicle_age_years']=12
 if case=='15':d['arrival_probability']=1.
 return d
def validate(d):
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact dispatch fields required')
 for k,lo,hi in [('backlog',0,12),('urgent_backlog',0,12),('arrival_batch',0,3),('horizon',1,6),('slot_minutes',15,120),('iterations',100,10000),('seed',0,100000)]:
  if type(d[k]) is not int or not lo<=d[k]<=hi:raise ValueError('Invalid '+k)
 for k,lo,hi in [('arrival_probability',0,1),('waiting_cost',0,100),('urgent_waiting_cost',0,200),('fuel_weight',0,50),('terminal_cost',0,200),('urgent_terminal_cost',0,400)]:
  if type(d[k]) not in (int,float) or not math.isfinite(d[k]) or not lo<=d[k]<=hi:raise ValueError('Invalid '+k)
 if d['urgent_waiting_cost']<d['waiting_cost'] or d['urgent_terminal_cost']<d['terminal_cost']:raise ValueError('Urgent costs must not be lower than routine costs')
 if not isinstance(d['vehicles'],list) or len(d['vehicles'])>5 or any(type(x) is not int or not 0<=x<=12 for x in d['vehicles']):raise ValueError('Invalid vehicle return times')
 ml.validate(1,d['travel']);ml.validate(4,d['fuel'])
 if any(d['fuel'][k]!=v for k,v in d['travel'].items()):raise ValueError('Inconsistent shared trip observations')

def solve(d,trip_slots,fuel):
 # State: remaining decision slots, routine and urgent queues, sorted vehicle busy slots.
 # Identical trips; whenever a vehicle is dispatched urgent jobs have precedence.
 p=d['arrival_probability'];batch=d['arrival_batch'];root=(d['horizon'],d['backlog'],d['urgent_backlog'],tuple(sorted(d['vehicles'])))
 fc=fuel*d['fuel_weight'];wc=d['waiting_cost'];uw=d['urgent_waiting_cost'];tc=d['terminal_cost'];ut=d['urgent_terminal_cost']
 def actions(s):return range(min(s[1]+s[2],s[3].count(0))+1)
 def split(s,a):u=min(s[2],a);return a-u,u
 def cost(s,a):r,u=split(s,a);return a*fc+(s[1]-r)*wc+(s[2]-u)*uw
 def advance(s,a,arr):
  h,b,u,v=s;r,q=split(s,a);busy=list(v);busy[:a]=[trip_slots]*a
  return h-1,b-r,u-q+(arr if h>1 else 0),tuple(sorted(max(0,x-1) for x in busy))
 def terminal(s):return s[1]*tc+s[2]*ut
 # Independent Bellman calculation: separate explicit state transition and reward arithmetic.
 @functools.lru_cache(None)
 def exact(h,b,u,v):
  if h==0:return b*tc+u*ut
  return min(exact_action((h,b,u,v),a) for a in range(min(b+u,sum(x==0 for x in v))+1))
 def exact_action(s,a):
  h,b,u,v=s;served_u=min(a,u);served_r=a-served_u;nr=b-served_r;nu=u-served_u
  free=sum(x==0 for x in v);nv=tuple(sorted([max(0,x-1) for x in v if x>0]+[trip_slots-1]*a+[0]*(free-a)))
  immediate=fc*a+wc*nr+uw*nu
  if h==1:return immediate+nr*tc+nu*ut
  return immediate+(1-p)*exact(h-1,nr,nu,nv)+p*exact(h-1,nr,nu+batch,nv)
 rng=random.Random(d['seed']);stats={};visits={}
 scale=max(1.,fc,wc,uw,tc,ut)
 def sample(s,a):return advance(s,a,batch if rng.random()<p else 0)
 def rollout(s):
  total=0.
  while s[0]:
   # Local heuristic compares avoided queue/terminal penalties against fuel;
   # no exact reference or future sampled arrivals are consulted.
   a=max(actions(s));u=min(s[2],a);r=a-u
   if fc>uw*s[0]+ut:u=0;r=0
   elif fc>wc*s[0]+tc:r=0
   a=u+r;total+=cost(s,a);s=sample(s,a)
  return total+terminal(s)
 def search(s):
  if not s[0]:return terminal(s)
  choices=list(actions(s));unseen=[a for a in choices if (s,a) not in stats]
  if unseen:
   a=rng.choice(unseen);value=cost(s,a)+rollout(sample(s,a))
  else:
   a=min(choices,key=lambda a:stats[s,a][1]/stats[s,a][0]-scale*.8*math.sqrt(math.log(max(2,visits[s]))/stats[s,a][0]));value=cost(s,a)+search(sample(s,a))
  n,total=stats.get((s,a),(0,0.));stats[s,a]=(n+1,total+value);visits[s]=visits.get(s,0)+1
  return value
 for _ in range(d['iterations']):search(root)
 rows=[]
 for a in actions(root):
  n,total=stats.get((root,a),(0,0.));r,u=split(root,a);rows.append(dict(dispatch=a,routine=r,urgent=u,visits=n,estimated_cost=total/n if n else None,exact_cost=exact_action(root,a)))
 chosen=max(rows,key=lambda r:(r['visits'],-r['dispatch']))
 @functools.lru_cache(None)
 def greedy(s):
  if not s[0]:return terminal(s)
  a=max(actions(s));return cost(s,a)+(1-p)*greedy(advance(s,a,0))+p*greedy(advance(s,a,batch))
 optimum=min(r['exact_cost'] for r in rows)
 return dict(dispatch_now=chosen['dispatch'],routine_now=chosen['routine'],urgent_now=chosen['urgent'],idle_reserved=root[3].count(0)-chosen['dispatch'],exact_optimal_actions=[r['dispatch'] for r in rows if abs(r['exact_cost']-optimum)<1e-8],exact_optimal_cost=optimum,chosen_exact_cost=chosen['exact_cost'],regret=max(0.,chosen['exact_cost']-optimum),greedy_expected_cost=greedy(root),greedy_dispatch=max(actions(root)),actions=rows,visited_states=len(visits),exact_states=exact.cache_info().currsize)
def execute(case,d):
 config(case);validate(d)
 t=ml.run(1,d['travel'])['travel_minutes'];f=ml.run(4,d['fuel'])['fuel_litres']
 if not math.isfinite(t) or not math.isfinite(f) or t<=0 or f<0:raise ValueError('Invalid prediction')
 slots=max(1,math.ceil(t/d['slot_minutes']));r=solve(d,slots,f)
 return dict(status='DISPATCH_REVIEW' if r['dispatch_now'] else 'HOLD_REVIEW',travel_minutes=t,fuel_litres=f,trip_slots=slots,**r)
