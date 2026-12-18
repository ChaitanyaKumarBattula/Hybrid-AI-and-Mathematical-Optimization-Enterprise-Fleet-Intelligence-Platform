"""Finite propositional STRIPS planning with nonnegative ML-derived action durations."""
import copy, heapq, math, itertools
from WEB_APP import models as ml
BASE=dict(weight_kg=400,capacity_kg=1000,parcel_count=35,staff_count=4,queue_length=2,departure_hour=9,vehicle_type='light_truck',depot_id='D01',handling_type='standard',weather='clear',distance_km=30,traffic_index=.3,historical_speed_kph=55,express_distance_km=50,express_traffic_index=.1,express_speed_kph=80,deadline_minutes=180,stock_available=True,payment_confirmed=True,vehicle_available=True,regular_open=True,express_open=True,packed=False,documents_ready=False,inspection_complete=False)
CASES=[
('01','Normal delivery','Build a complete plan from an unprepared order.'),
('02','Prepacked shipment','Skip packing when already packed.'),
('03','Documents already ready','Skip document preparation.'),
('04','Inspection complete','Skip inspection.'),
('05','Warehouse congestion','Compare loading action with normal case.'),
('06','Regular route closed','Use the express route only.'),
('07','Express route closed','Use the regular route only.'),
('08','Peak traffic','Increase regular route congestion and reduce speed.'),
('09','Stock unavailable','No plan until stock is available.'),
('10','Payment pending','No plan until payment confirmed.'),
('11','Deadline impossible','Find fastest feasible workflow but report missed deadline.'),
('12','Invalid payload','Reject negative weight.'),
('13','Vehicle unavailable','No plan without a vehicle.'),
('14','Both roads closed','No delivery plan.'),
('15','Heavy payload','No plan if weight exceeds capacity.')]
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 d=copy.deepcopy(BASE)
 changes={'02':{'packed':True},'03':{'documents_ready':True},'04':{'inspection_complete':True},'05':{'staff_count':1,'queue_length':12},'06':{'regular_open':False},'07':{'express_open':False},'08':{'traffic_index':.98,'historical_speed_kph':20},'09':{'stock_available':False},'10':{'payment_confirmed':False},'11':{'deadline_minutes':10},'12':{'weight_kg':-1},'13':{'vehicle_available':False},'14':{'regular_open':False,'express_open':False},'15':{'weight_kg':1200}}
 d.update(changes.get(case,{}));return d
def validate(d):
 if not isinstance(d,dict) or set(d)!=set(BASE):raise ValueError('Exact observation fields required')
 for k,v in BASE.items():
  x=d[k]
  if type(v) is bool:
   if type(x) is not bool:raise ValueError('Invalid '+k)
  elif isinstance(v,(int,float)):
   if type(x) not in (int,float) or not math.isfinite(x):raise ValueError('Invalid '+k)
 for k,lo,hi in [('weight_kg',7,1400),('capacity_kg',100,1400),('deadline_minutes',1,2000)]:
  if not lo<=d[k]<=hi:raise ValueError('Invalid '+k)
def action(name,pre,add,delete,cost,source):
 return dict(name=name,pre=sorted(pre),add=sorted(add),delete=sorted(delete),minutes=float(cost),source=source)
def apply(s,a):
 if set(a['pre'])<=s:return (s-set(a['delete']))|set(a['add'])
def plan(initial,actions):
 start=frozenset(initial);q=[(0,0,start,[])];best={start:0};seq=itertools.count(1);expanded=0
 while q:
  g,_,s,path=heapq.heappop(q)
  if g>best[s]+1e-9:continue
  expanded+=1
  if 'delivered' in s:return path,g,expanded
  for a in actions:
   nxt=apply(s,a)
   if nxt is None:continue
   nxt=frozenset(nxt);v=g+a['minutes']
   if v<best.get(nxt,math.inf)-1e-9:
    best[nxt]=v;heapq.heappush(q,(v,next(seq),nxt,path+[a]))
 return None,None,expanded
def oracle(initial,actions):
 # independent exhaustive enumeration of action sequences, no repeated actions.
 best=math.inf;count=0
 def walk(s,remaining,g):
  nonlocal best,count
  count+=1
  if 'delivered' in s:best=min(best,g);return
  for i in remaining:
   a=actions[i]
   if all(x in s for x in a['pre']):
    t=set(s)
    for x in a['delete']:t.discard(x)
    t.update(a['add'])
    walk(t,remaining-{i},g+a['minutes'])
 walk(set(initial),set(range(len(actions))),0.)
 return (None if math.isinf(best) else best),count
def execute(case,d):
 config(case);validate(d)
 loading=dict(parcel_count=d['parcel_count'],total_weight_kg=d['weight_kg'],load_fraction=min(1,d['weight_kg']/d['capacity_kg']),staff_count=d['staff_count'],queue_length=d['queue_length'],departure_hour=d['departure_hour'],vehicle_type=d['vehicle_type'],depot_id=d['depot_id'],handling_type=d['handling_type'])
 models={'ML13':{'inputs':loading,'output':ml.run(13,loading)}}
 for route in ('regular','express'):
  e=route=='express'
  x=dict(distance_km=d['express_distance_km' if e else 'distance_km'],traffic_index=d['express_traffic_index' if e else 'traffic_index'],historical_speed_kph=d['express_speed_kph' if e else 'historical_speed_kph'],departure_hour=d['departure_hour'],load_fraction=loading['load_fraction'],vehicle_type=d['vehicle_type'],weather=d['weather'],road_type='highway' if e else 'urban')
  models['ML01_'+route]={'inputs':x,'output':ml.run(1,x)}
 load=models['ML13']['output']['loading_minutes']
 initial={'at_depot'}
 for k in ('stock_available','payment_confirmed','vehicle_available','regular_open','express_open','packed','documents_ready','inspection_complete'):
  if d[k]:initial.add(k)
 if d['weight_kg']<=d['capacity_kg']:initial.add('capacity_ok')
 actions=[
 action('Pack shipment',['stock_available','at_depot'],['packed'],[],8,'Direct policy minutes'),
 action('Prepare documents',['payment_confirmed','at_depot'],['documents_ready'],[],6,'Direct policy minutes'),
 action('Inspect vehicle',['vehicle_available','at_depot'],['inspection_complete'],[],10,'Direct policy minutes'),
 action('Load shipment',['stock_available','packed','documents_ready','inspection_complete','capacity_ok','vehicle_available','at_depot'],['loaded'],[],load,'ML13 Extra Trees')]
 for route in ('regular','express'):
  actions.append(action('Travel via '+route,['loaded','payment_confirmed',route+'_open','at_depot','vehicle_available','capacity_ok'],['at_customer'],['at_depot'],models['ML01_'+route]['output']['travel_minutes'],'ML01 Random Forest'))
 actions.append(action('Obtain delivery confirmation',['at_customer','loaded'],['delivered'],['loaded'],5,'Direct policy minutes'))
 if any(not math.isfinite(a['minutes']) or a['minutes']<=0 for a in actions):raise ValueError('Invalid model duration')
 path,g,expanded=plan(initial,actions);ref,count=oracle(initial,actions)
 match=(g is None and ref is None) or (g is not None and ref is not None and abs(g-ref)<1e-8)
 if not match:raise RuntimeError('Independent planning reference mismatch')
 state=set(initial);elapsed=0;steps=[]
 for a in path or []:
  before=sorted(state);state=apply(state,a);elapsed+=a['minutes'];steps.append({**a,'before':before,'after':sorted(state),'elapsed_minutes':elapsed})
 blockers=[k for k in ('stock_available','payment_confirmed','vehicle_available','capacity_ok') if k not in initial]
 if not {'regular_open','express_open'}&initial:blockers.append('no_open_route')
 return dict(case=case,status='INFEASIBLE' if g is None else 'DEADLINE_MET' if g<=d['deadline_minutes'] else 'DEADLINE_MISSED',initial=sorted(initial),goal=['delivered'],actions=actions,steps=steps,total_minutes=g,deadline_minutes=d['deadline_minutes'],reference_minutes=ref,reference_match=match,expanded=expanded,oracle_visits=count,blockers=blockers,model_evidence=models,limitations='Single shipment, one vehicle, sequential actions, static departure predictions, illustrative policy durations. No real dispatch. Deadline is assessed against minimum-duration plan; no field validation.')
