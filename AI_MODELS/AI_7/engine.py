"""Seeded evolutionary allocation of sequential dedicated delivery trips, not route sequencing."""
import itertools, math, random, functools
from WEB_APP import models as ml
CASES=[('01','Normal fleet allocation','Allocate six trips across three vehicles.'),('02','Fuel-sensitive allocation','Increase fuel weight.'),('03','Time-sensitive allocation','Prioritise fleet workload duration.'),('04','Vehicle unavailable','Remove one vehicle from eligibility.'),('05','Heavy consignments','Respect individual payload limits.'),('06','Short shift','Respect available vehicle minutes.'),('07','Peak traffic','Recompute trip predictions under congestion.'),('08','All vehicles unavailable','Prove infeasibility.'),('09','Oversized consignment','Prove infeasibility.'),('10','Insufficient shift capacity','Prove infeasibility.'),('11','Invalid distance','Reject observations outside both model domains.'),('12','Single consignment','Boundary case.'),('13','Ten trips','Larger search, no exact optimality claim.'),('14','One available vehicle','Multiple trips assigned to the same vehicle.'),('15','Vehicle age comparison','Change only age observations from normal case.')]

def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 vehicles=[dict(id=f'V{i+1}',vehicle_type=t,capacity_kg=c,age_years=a,shift_minutes=480,available=True) for i,(t,c,a) in enumerate([('van',1200,3),('light_truck',3500,5),('truck',7000,8)])]
 jobs=[dict(id=f'J{i+1}',weight_kg=w,distance_km=d,traffic_index=.3,historical_speed_kph=55,departure_hour=9,weather='clear',road_type='urban',gradient_pct=2,service_minutes=12) for i,(w,d) in enumerate([(800,24),(1000,40),(2200,32),(3000,50),(4500,28),(900,18)])]
 d=dict(vehicles=vehicles,jobs=jobs,fuel_weight=3,time_weight=.3,seed=31)
 if case=='02':d.update(fuel_weight=20,time_weight=.1)
 if case=='03':d.update(fuel_weight=.1,time_weight=3)
 if case=='04':vehicles[0]['available']=False
 if case=='05':jobs[0]['weight_kg']=6000;jobs[1]['weight_kg']=4500
 if case=='06':vehicles[0]['shift_minutes']=100
 if case=='07':
  for j in jobs:j.update(traffic_index=.9,historical_speed_kph=28)
 if case=='08':
  for v in vehicles:v['available']=False
 if case=='09':jobs[0]['weight_kg']=9000
 if case=='10':
  for v in vehicles:v['shift_minutes']=10
 if case=='11':jobs[0]['distance_km']=-1
 if case=='12':d['jobs']=jobs[:1]
 if case=='13':d['jobs']+= [{**jobs[i], 'id':f'J{i+7}'} for i in range(4)]
 if case=='14':vehicles[0]['available']=vehicles[1]['available']=False;vehicles[2]['shift_minutes']=900
 if case=='15':vehicles[0]['age_years']=12;vehicles[2]['age_years']=1
 return d

def validate(d):
 if not isinstance(d,dict) or set(d)!={'vehicles','jobs','fuel_weight','time_weight','seed'}:raise ValueError('Exact allocation fields required')
 def num(x,lo,hi):return type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi
 if not num(d['fuel_weight'],0,50) or not num(d['time_weight'],0,50) or d['fuel_weight']+d['time_weight']<=0:raise ValueError('Positive objective weight required')
 if type(d['seed']) is not int or not 0<=d['seed']<=100000:raise ValueError('Invalid seed')
 for name,lo,hi in [('vehicles',1,4),('jobs',1,10)]:
  rows=d[name]
  if not isinstance(rows,list) or not lo<=len(rows)<=hi:raise ValueError('Invalid '+name+' count')
  keys=set(config('01')[name][0]);ids=[]
  for r in rows:
   if not isinstance(r,dict) or set(r)!=keys or not isinstance(r['id'],str) or not r['id'] or len(r['id'])>24:raise ValueError('Invalid '+name+' record')
   ids.append(r['id'])
   if name=='vehicles':
    if type(r['available']) is not bool or r['vehicle_type'] not in ('van','light_truck','truck') or not num(r['capacity_kg'],1,20000) or not num(r['age_years'],1,12) or not num(r['shift_minutes'],1,1440):raise ValueError('Invalid vehicle')
   else:
    if not num(r['weight_kg'],1,20000) or not num(r['service_minutes'],0,180):raise ValueError('Invalid shipment')
    for n in (1,4):ml.validate(n,features(n,r,{'capacity_kg':20000,'vehicle_type':'truck','age_years':5}))
  if len(set(ids))!=len(ids):raise ValueError('Duplicate IDs')

def features(n,j,v):
 x={k:j[k] for k in ('distance_km','traffic_index','historical_speed_kph','departure_hour','weather','road_type')};x.update(load_fraction=j['weight_kg']/v['capacity_kg'],vehicle_type=v['vehicle_type'])
 if n==4:x.update(vehicle_age_years=v['age_years'],gradient_pct=j['gradient_pct'])
 return x
@functools.lru_cache(maxsize=1024)
def predict(n,items):return ml.run(n,dict(items))

def matrix(d):
 rows=[]
 for j in d['jobs']:
  row=[]
  for v in d['vehicles']:
   if not v['available'] or j['weight_kg']>v['capacity_kg']:row.append(None);continue
   a,b=[features(n,j,v) for n in (1,4)];t=predict(1,tuple(sorted(a.items())))['travel_minutes'];f=predict(4,tuple(sorted(b.items())))['fuel_litres']
   if not math.isfinite(t) or not math.isfinite(f) or min(t,f)<=0:raise RuntimeError('Invalid supplied-model prediction')
   row.append(dict(minutes=t+j['service_minutes'],fuel=f,travel_minutes=t,ML01_inputs=a,ML04_inputs=b))
  rows.append(row)
 return rows

def evaluate(g,m,d):
 loads=[0.]*len(d['vehicles']);fuel=0.;invalid=0
 for i,k in enumerate(g):
  p=m[i][k]
  if p is None:invalid+=1;continue
  loads[k]+=p['minutes'];fuel+=p['fuel']
 excess=sum(max(0,t-v['shift_minutes']) for t,v in zip(loads,d['vehicles']))
 obj=d['fuel_weight']*fuel+d['time_weight']*max(loads)
 return (invalid,excess,obj),loads,fuel

def ga(m,d):
 rng=random.Random(d['seed']);n=len(m);k=len(d['vehicles']);eligible=[[i for i,x in enumerate(row) if x is not None] for row in m]
 if any(not x for x in eligible):return None,[],0
 def sample():return tuple(rng.choice(x) for x in eligible)
 def score(g):return evaluate(g,m,d)[0]
 pop=[sample() for _ in range(64)];best=None;history=[]
 # Separate greedy baseline is not seeded into the GA.
 for gen in range(71):
  pop.sort(key=lambda g:(score(g),g));candidate=pop[0]
  if best is None or (score(candidate),candidate)<(score(best),best):best=candidate
  s=score(best);history.append(dict(generation=gen,invalid=s[0],excess_minutes=s[1],objective=s[2] if s[:2]==(0,0) else None))
  if gen==70:break
  nextpop=pop[:4]
  while len(nextpop)<64:
   a,b=[min(rng.sample(pop,3),key=score) for _ in range(2)]
   child=tuple(rng.choice(eligible[i]) if rng.random()<.15 else (a[i] if rng.random()<.5 else b[i]) for i in range(n));nextpop.append(child)
  pop=nextpop
 return best,history,64+70*60

def reference(m,d):
 # Independent exhaustive feasible assignment enumeration (small cases only).
 if len(m)>7:return None
 best=None;count=0
 for g in itertools.product(*[[k for k,p in enumerate(row) if p is not None] for row in m]):
  loads=[sum(m[i][k]['minutes'] for i,x in enumerate(g) if x==k) for k in range(len(d['vehicles']))]
  if any(t>v['shift_minutes'] for t,v in zip(loads,d['vehicles'])):continue
  count+=1;f=sum(m[i][k]['fuel'] for i,k in enumerate(g));cost=d['fuel_weight']*f+d['time_weight']*max(loads)
  if best is None or cost<best:best=cost
 return dict(optimum=best,feasible_count=count)

def greedy(m,d):
 loads=[0.]*len(d['vehicles']);fuel=0;g=[]
 for row in m:
  candidates=[]
  for k,p in enumerate(row):
   if p is None or loads[k]+p['minutes']>d['vehicles'][k]['shift_minutes']:continue
   t=loads.copy();t[k]+=p['minutes'];c=d['fuel_weight']*(fuel+p['fuel'])+d['time_weight']*max(t);candidates.append((c,k))
  if not candidates:return None
  _,k=min(candidates);g.append(k);loads[k]+=row[k]['minutes'];fuel+=row[k]['fuel']
 return dict(objective=evaluate(g,m,d)[0][2],assignment=g)

def execute(case,d):
 config(case);validate(d);m=matrix(d);g,h,n=ga(m,d);ref=reference(m,d);base=greedy(m,d);score,loads,fuel=evaluate(g,m,d) if g is not None else ((1,0,0),[],0)
 feasible=score[:2]==(0,0);opt=ref['optimum'] if ref is not None else None
 if feasible and ref is not None and (opt is None or score[2]<opt-1e-8):raise RuntimeError('Reference inconsistency')
 status='FEASIBLE_REVIEW' if feasible else 'INFEASIBLE_PROVEN' if ref is not None and opt is None else 'NO_FEASIBLE_PLAN_FOUND'
 return dict(case=case,status=status,assignment=[dict(job=j['id'],vehicle=d['vehicles'][k]['id'],**m[i][k]) for i,(j,k) in enumerate(zip(d['jobs'],g))] if feasible else [],vehicle_minutes=dict(zip([v['id'] for v in d['vehicles']],loads)) if feasible else {},fuel_litres=fuel if feasible else None,makespan_minutes=max(loads) if feasible else None,objective=score[2] if feasible else None,reference=ref,optimality_gap_pct=100*(score[2]-opt)/opt if feasible and opt is not None else None,greedy=base,history=h,evaluations=n,predictions=m,limitations='One dedicated trip per consignment; distance is the complete assumed trip, frozen observations, sequential vehicle workload with no concurrent trips, no routing, no time windows, no actual dispatch. Generated scenarios; ML transfer to operational allocation not field validated. GA is heuristic; exact reference only for <=7 jobs.')
