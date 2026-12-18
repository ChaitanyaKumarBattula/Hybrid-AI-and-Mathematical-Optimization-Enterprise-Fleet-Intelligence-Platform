"""Bounded directed single-vehicle round-trip ACO with frozen supplied-model costs."""
import math, random, itertools, re
from AI_MODELS.AI_7.engine import predict
from WEB_APP import models as ml
CASES=[('01','Normal multi-stop delivery','Five stops and depot return.'),('02','Fuel priority','Increase fuel objective weight.'),('03','Time priority','Increase time objective weight.'),('04','Directed road closure','Close one directed connection.'),('05','Peak traffic','Higher traffic and lower historical speed.'),('06','Short shift','No feasible tour within a ten-minute shift.'),('07','Payload exceeded','Operationally infeasible starting payload.'),('08','Isolated stop','Close every connection into one required stop.'),('09','Invalid coordinate','Reject coordinates outside the supported region.'),('10','Single stop','Boundary case with return to depot.'),('11','Nine stops','Larger heuristic search; no exact reference.'),('12','Asymmetric traffic','Change one stop congestion observation.'),('13','Vehicle unavailable','Prove operational infeasibility.'),('14','Vehicle age comparison','Change fuel model age observation only.'),('15','No return road','Close all inbound depot connections.')]

def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 stops=[dict(id=f'S{i+1}',x_km=x,y_km=y,payload_kg=w,service_minutes=8,traffic_index=t) for i,(x,y,w,t) in enumerate([(8,6,180,.25),(16,4,220,.65),(22,15,160,.4),(10,23,210,.7),(3,16,150,.35),(30,7,170,.45),(34,22,140,.6),(22,32,100,.3),(5,34,130,.55)])]
 d=dict(stops=stops[:5],vehicle_type='light_truck',capacity_kg=3500,vehicle_age_years=5,vehicle_available=True,shift_minutes=480,historical_speed_kph=55,departure_hour=9,weather='clear',road_type='urban',gradient_pct=2,depot_traffic=.3,blocked_arcs='',fuel_weight=3,time_weight=.3,seed=32)
 if case=='02':d.update(fuel_weight=20,time_weight=.01)
 if case=='03':d.update(fuel_weight=.01,time_weight=3)
 if case=='04':d['blocked_arcs']='S1>S2'
 if case=='05':
  d.update(historical_speed_kph=28,depot_traffic=.95,shift_minutes=900)
  for s in d['stops']:s['traffic_index']=.95
 if case=='06':d['shift_minutes']=10
 if case=='07':d['capacity_kg']=500
 if case=='08':d['blocked_arcs']=','.join(f'{x}>S3' for x in ['Depot','S1','S2','S4','S5'])
 if case=='09':d['stops'][0]['x_km']=-1
 if case=='10':d['stops']=stops[:1]
 if case=='11':d.update(stops=stops,shift_minutes=900)
 if case=='12':d['stops'][1]['traffic_index']=.98
 if case=='13':d['vehicle_available']=False
 if case=='14':d['vehicle_age_years']=12
 if case=='15':d['blocked_arcs']=','.join(f'S{i}>Depot' for i in range(1,6))
 return d

def num(x,lo,hi):return type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi

def validate(d):
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact routing fields required')
 if not isinstance(d['stops'],list) or not 1<=len(d['stops'])<=9:raise ValueError('1–9 stops required')
 ids=['Depot'];points=[(0,0)]
 for s in d['stops']:
  if not isinstance(s,dict) or set(s)!=set(config('01')['stops'][0]) or not isinstance(s['id'],str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,20}',s['id']) or s['id'] in ids:raise ValueError('Invalid or duplicate stop ID')
  for k,lo,hi in [('x_km',0,60),('y_km',0,60),('payload_kg',1,20000),('service_minutes',0,180),('traffic_index',0,1)]:
   if not num(s[k],lo,hi):raise ValueError('Invalid '+k)
  ids.append(s['id']);points.append((s['x_km'],s['y_km']))
 for k,lo,hi in [('capacity_kg',1,20000),('shift_minutes',1,1440),('fuel_weight',0,50),('time_weight',0,50),('depot_traffic',0,1)]:
  if not num(d[k],lo,hi):raise ValueError('Invalid '+k)
 if type(d['vehicle_available']) is not bool or type(d['seed']) is not int or not 0<=d['seed']<=100000 or d['fuel_weight']+d['time_weight']<=0:raise ValueError('Invalid availability, seed or weights')
 if not isinstance(d['blocked_arcs'],str) or len(d['blocked_arcs'])>10000:raise ValueError('Invalid blocked arcs')
 arcs=set()
 for x in d['blocked_arcs'].split(','):
  if not x.strip():continue
  a=x.strip().split('>')
  if len(a)!=2 or any(v not in ids for v in a) or a[0]==a[1]:raise ValueError('Unknown or malformed directed arc: '+x)
  arcs.add(tuple(a))
 for a,b in itertools.combinations(points,2):
  if not 3.01<=math.dist(a,b)*1.2<=149:raise ValueError('Estimated road distance must be 3.01–149 km between all nodes')
 for n in (1,4):ml.validate(n,features(n,d,10,.3,.5))
 return ids,points,arcs

def features(n,d,dist,traffic,load):
 x=dict(distance_km=dist,traffic_index=traffic,historical_speed_kph=d['historical_speed_kph'],departure_hour=d['departure_hour'],load_fraction=load,vehicle_type=d['vehicle_type'],weather=d['weather'],road_type=d['road_type'])
 if n==4:x.update(vehicle_age_years=d['vehicle_age_years'],gradient_pct=d['gradient_pct'])
 return x

def matrix(d,ids,points,arcs):
 traffic=[d['depot_traffic']]+[s['traffic_index'] for s in d['stops']];load=sum(s['payload_kg'] for s in d['stops'])/d['capacity_kg'];rows=[]
 for i,a in enumerate(ids):
  row=[]
  for j,b in enumerate(ids):
   if i==j or (a,b) in arcs:row.append(None);continue
   dist=1.2*math.dist(points[i],points[j]);x,y=[features(n,d,dist,traffic[j],load) for n in (1,4)]
   t=predict(1,tuple(sorted(x.items())))['travel_minutes'];f=predict(4,tuple(sorted(y.items())))['fuel_litres']
   if not all(math.isfinite(v) and v>0 for v in (t,f)):raise RuntimeError('Invalid model prediction')
   row.append(dict(distance_km=dist,travel_minutes=t,fuel_litres=f,ML01_inputs=x,ML04_inputs=y))
  rows.append(row)
 return rows

def costs(d,m):return [[None if p is None else d['fuel_weight']*p['fuel_litres']+d['time_weight']*p['travel_minutes'] for p in row] for row in m]

def measure(route,m,d):
 if route is None:return None
 legs=[m[a][b] for a,b in zip(route,route[1:])]
 if any(p is None for p in legs):return None
 t=sum(p['travel_minutes'] for p in legs)+sum(s['service_minutes'] for s in d['stops']);f=sum(p['fuel_litres'] for p in legs)
 if t>d['shift_minutes']+1e-9:return None
 return dict(objective=d['fuel_weight']*f+d['time_weight']*t,total_minutes=t,fuel_litres=f,distance_km=sum(p['distance_km'] for p in legs))

def exact(m,d):
 if len(m)>8:return None
 best=None;count=0;route=None
 for p in itertools.permutations(range(1,len(m))):
  r=(0,*p,0);edges=[m[a][b] for a,b in zip(r,r[1:])]
  if any(x is None for x in edges):continue
  t=sum(x['travel_minutes'] for x in edges)+sum(x['service_minutes'] for x in d['stops'])
  if t>d['shift_minutes']+1e-9:continue
  f=sum(x['fuel_litres'] for x in edges);score=d['time_weight']*t+d['fuel_weight']*f;count+=1
  if best is None or score<best:best=score;route=r
 return dict(optimum=best,feasible_count=count,route=route)

def greedy(m,d):
 c=costs(d,m);left=set(range(1,len(m)));route=[0]
 while left:
  options=[j for j in sorted(left) if c[route[-1]][j] is not None]
  if not options:return None
  j=min(options,key=lambda j:(c[route[-1]][j],j));route.append(j);left.remove(j)
 route.append(0);v=measure(route,m,d)
 return None if v is None else dict(route=route,**v)

def aco(m,d):
 rng=random.Random(d['seed']);n=len(m);c=costs(d,m);tau=[[1.]*n for _ in range(n)];best=None;bestscore=math.inf;history=[];feasible_samples=0
 for iteration in range(60):
  colony=[]
  for _ in range(32):
   left=set(range(1,n));route=[0]
   while left:
    a=route[-1];choices=[b for b in sorted(left) if c[a][b] is not None and (len(left)>1 or c[b][0] is not None)]
    if not choices:break
    w=[tau[a][b]/max(c[a][b],1e-9)**2 for b in choices];b=rng.choices(choices,weights=w,k=1)[0];route.append(b);left.remove(b)
   if left:continue
   route.append(0);v=measure(route,m,d)
   if v is None:continue
   feasible_samples+=1;score=v['objective'];colony.append((score,route))
   if score<bestscore:bestscore=score;best=route
  for a in range(n):
   for b in range(n):tau[a][b]=max(.001,tau[a][b]*.8)
  for score,route in sorted(colony)[:4]:
   for a,b in zip(route,route[1:]):tau[a][b]+=10/max(score,1e-9)
  if best is not None:
   for a,b in zip(best,best[1:]):tau[a][b]+=10/max(bestscore,1e-9)
  history.append(dict(iteration=iteration+1,objective=None if best is None else bestscore))
 return best,history,feasible_samples

LIMITS='Generated planar coordinates; 1.2 × straight-line distance is an illustrative road estimate, not a road network. Frozen initial payload and departure observations on every leg; no evolving load, time windows, live traffic or dispatch. Trip-trained ML transfer to legs is unvalidated. Exact reference only through seven stops; ACO cannot generally prove optimality or infeasibility.'
def execute(case,d):
 config(case);ids,points,arcs=validate(d);payload=sum(s['payload_kg'] for s in d['stops']);reason=None
 if not d['vehicle_available']:reason='Vehicle unavailable'
 elif payload>d['capacity_kg']:reason='Starting payload exceeds capacity'
 if reason:return dict(case=case,status='INFEASIBLE_PROVEN',reason=reason,route=[],legs=[],objective=None,total_minutes=None,fuel_litres=None,distance_km=None,reference=None,greedy=None,optimality_gap_pct=None,history=[],predictions=[],feasible_samples=0,limitations=LIMITS)
 m=matrix(d,ids,points,arcs);r,h,count=aco(m,d);ref=exact(m,d);g=greedy(m,d);v=measure(r,m,d)
 if v and ref is not None and (ref['optimum'] is None or v['objective']<ref['optimum']-1e-7):raise RuntimeError('Reference inconsistency')
 status='FEASIBLE_REVIEW' if v else 'INFEASIBLE_PROVEN' if ref is not None and ref['feasible_count']==0 else 'NO_FEASIBLE_PLAN_FOUND'
 if ref is not None and ref['route'] is not None:ref['route']=[ids[x] for x in ref['route']]
 if g:g['route']=[ids[x] for x in g['route']]
 return dict(case=case,status=status,reason=None if v else 'No feasible tour found within directed links and shift',route=[ids[x] for x in r] if v else [],legs=[dict(origin=ids[a],destination=ids[b],**m[a][b]) for a,b in zip(r,r[1:])] if v else [],**(v or dict(objective=None,total_minutes=None,fuel_litres=None,distance_km=None)),reference=ref,greedy=g,optimality_gap_pct=100*(v['objective']-ref['optimum'])/ref['optimum'] if v and ref and ref['optimum'] is not None else None,history=h,predictions=m,feasible_samples=count,limitations=LIMITS)
