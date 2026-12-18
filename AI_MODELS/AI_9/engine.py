
"""Single-process, bounded Contract Net simulation. No external dispatch."""
import math, copy
from AI_MODELS.AI_7 import engine as trips
from AI_MODELS.AI_4 import engine as health
from WEB_APP import models as ml
CASES=[
('01','Normal negotiation','Three vehicles bid for six shipments.'),
('02','Urgent shipment','Prioritise the final shipment.'),
('03','Vehicle withdrawal','Cancel contracts for V1 before execution and reannounce.'),
('04','Depot congestion','Increase queue and reduce staff.'),
('05','High breakdown risk','Elevated risk excludes V1.'),
('06','Inspection hold','Exclude V1 by policy.'),
('07','Peak traffic','Journey predictions affect bids.'),
('08','No vehicles','All refuse.'),
('09','Excess payload','Oversized shipment receives no bid.'),
('10','Tight deadline','First shipment receives no feasible bid.'),
('11','Invalid distance','Reject invalid observations.'),
('12','Single shipment','Boundary case.'),
('13','Loading bay closed','No loading resources.'),
('14','Fuel priority','Change fuel weight.'),
('15','Withdrawal without backup','Reannounce but no backup can accept.')]
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 d=trips.config('01'); d.pop('seed')
 d.update(staff_count=4,queue_length=2,bays=2,withdraw_vehicle='')
 for j in d['jobs']:
  j.update(deadline_minutes=480,priority=2,parcel_count=40,handling_type='standard')
 for v in d['vehicles']:
  v.update(inspection_hold=False,health=health.vehicle(v['id'],v['vehicle_type'],v['capacity_kg'])['health'])
 if case=='02':d['jobs'][-1]['priority']=5
 if case=='03':d['withdraw_vehicle']='V1'
 if case=='04':d.update(staff_count=1,queue_length=12,bays=1)
 if case=='05':d['vehicles'][0]['health'].update(age_years=11,odometer_km=340000,days_since_service=110,engine_temp_c=105,vibration_mm_s=5.4,battery_voltage=11.4,fault_count=6,weekly_km=1900)
 if case=='06':d['vehicles'][0]['inspection_hold']=True
 if case=='07':
  for j in d['jobs']:j.update(traffic_index=.9,historical_speed_kph=28)
 if case=='08':
  for v in d['vehicles']:v['available']=False
 if case=='09':d['jobs'][0]['weight_kg']=9000
 if case=='10':d['jobs'][0]['deadline_minutes']=5
 if case=='11':d['jobs'][0]['distance_km']=-1
 if case=='12':d['jobs']=d['jobs'][:1]
 if case=='13':d['bays']=0
 if case=='14':d.update(fuel_weight=20,time_weight=.1)
 if case=='15':
  d['jobs']=d['jobs'][:1];d['withdraw_vehicle']='V1'
  for v in d['vehicles'][1:]:v['available']=False
 # ML13 training domain max 1400 kg; use smaller shipments in this workbench.
 for j in d['jobs']:
  if case!='09' or j['id']!='J1':j['weight_kg']=min(j['weight_kg'],1400)
 return d
def load_features(j,v,d):
 return dict(parcel_count=j['parcel_count'],total_weight_kg=j['weight_kg'],load_fraction=j['weight_kg']/v['capacity_kg'],staff_count=d['staff_count'],queue_length=d['queue_length'],departure_hour=j['departure_hour'],vehicle_type=v['vehicle_type'],depot_id='D01',handling_type=j['handling_type'])
def validate(d):
 base=config('01')
 if not isinstance(d,dict) or set(d)!=set(base):raise ValueError('Exact coordination fields required')
 for k in ('staff_count','queue_length','bays'):
  lo,hi={'staff_count':(1,6),'queue_length':(0,12),'bays':(0,4)}[k]
  if type(d[k]) is not int or not lo<=d[k]<=hi:raise ValueError('Invalid '+k)
 for k in ('jobs','vehicles'):
  if not isinstance(d[k],list) or not d[k] or any(not isinstance(x,dict) or set(x)!=set(base[k][0]) for x in d[k]):raise ValueError('Invalid '+k)
 reduced={k:[{f:x[f] for f in trips.config('01')[k][0]} for x in d[k]] for k in ('jobs','vehicles')}
 trips.validate(dict(**reduced,fuel_weight=d['fuel_weight'],time_weight=d['time_weight'],seed=0))
 if d['withdraw_vehicle'] not in ['']+[v['id'] for v in d['vehicles']]:raise ValueError('Unknown withdrawn vehicle')
 for v in d['vehicles']:
  if type(v['inspection_hold']) is not bool or not isinstance(v['health'],dict) or v['health'].get('vehicle_type')!=v['vehicle_type']:raise ValueError('Invalid vehicle health')
  ml.validate(5,v['health'])
 for j in d['jobs']:
  if type(j['priority']) is not int or not 1<=j['priority']<=5 or not health.num(j['deadline_minutes'],1,1440) or not health.num(j['parcel_count'],1,395,True) or j['handling_type'] not in ('standard','fragile','pallet'):raise ValueError('Invalid shipment policy')
  if j['weight_kg']<=1400:ml.validate(13,load_features(j,dict(vehicle_type='truck',capacity_kg=7000),d))
def execute(case,d):
 config(case);validate(d)
 events=[]; contracts=[];unassigned=[];excluded=set(); clocks={v['id']:0. for v in d['vehicles']}; bays=[0.]*d['bays']
 risks={v['id']:ml.run(5,v['health']) for v in d['vehicles']}
 def emit(sender,receiver,kind,job='',**detail):events.append(dict(sequence=len(events)+1,sender=sender,receiver=receiver,performative=kind,job=job,**detail))
 def auction(j,round):
  jid=j['id'];emit('Shipment:'+jid,'Coordinator','REQUEST',jid,round=round)
  emit('Coordinator','Vehicle agents','CFP',jid,round=round)
  bids=[]
  for v in d['vehicles']:
   vid=v['id']; reason=''
   if not v['available'] or vid in excluded:reason='Unavailable'
   elif v['inspection_hold'] or risks[vid]['risk_flag']:reason='Inspection or illustrative risk hold'
   elif j['weight_kg']>v['capacity_kg']:reason='Payload exceeds capacity'
   elif j['weight_kg']>1400:reason='Outside ML13 validated input domain'
   elif not bays:reason='No loading bay'
   if not reason:
    a,b=[trips.features(n,j,v) for n in (1,4)]
    t=trips.predict(1,tuple(sorted(a.items())))['travel_minutes'];f=trips.predict(4,tuple(sorted(b.items())))['fuel_litres']
    lf=load_features(j,v,d);l=trips.predict(13,tuple(sorted(lf.items())))['loading_minutes']
    if not all(math.isfinite(x) and x>0 for x in (t,f,l)):raise RuntimeError('Invalid prediction')
    bay=min(range(len(bays)),key=lambda i:(max(bays[i],clocks[vid]),i))
    start=max(bays[bay],clocks[vid]);end=start+l+t+j['service_minutes']
    if end>min(j['deadline_minutes'],v['shift_minutes']):reason='Deadline or shift exceeded'
    else:
     bid=dict(job=jid,vehicle=vid,bay=bay+1,start=start,loading_end=start+l,end=end,travel_minutes=t,loading_minutes=l,fuel_litres=f,risk=risks[vid]['probability'],score=d['fuel_weight']*f+d['time_weight']*end,ML01_inputs=a,ML04_inputs=b,ML13_inputs=lf)
     bids.append(bid);emit('Vehicle:'+vid,'Coordinator','PROPOSE',jid,bid=bid,round=round)
   if reason:emit('Vehicle:'+vid,'Coordinator','REFUSE',jid,reason=reason,round=round)
  if not bids:unassigned.append(jid);emit('Coordinator','Shipment:'+jid,'FAILURE',jid,round=round);return
  win=min(bids,key=lambda x:(x['score'],x['vehicle']))
  for b in bids:emit('Coordinator','Vehicle:'+b['vehicle'],'ACCEPT_PROPOSAL' if b is win else 'REJECT_PROPOSAL',jid,round=round)
  clocks[win['vehicle']]=win['end'];bays[win['bay']-1]=win['loading_end'];contracts.append(win)
  emit('Depot','Coordinator','RESERVE',jid,bay=win['bay'],start=win['start'],end=win['loading_end'],round=round)
  emit('Vehicle:'+win['vehicle'],'Coordinator','INFORM_PLANNED',jid,round=round)
 ordered=sorted(d['jobs'],key=lambda j:(-j['priority'],j['deadline_minutes'],j['id']))
 for j in ordered:auction(j,1)
 initial=copy.deepcopy(contracts)
 if d['withdraw_vehicle']:
  vid=d['withdraw_vehicle'];excluded.add(vid);emit('Disruption','Coordinator','WITHDRAW',vehicle=vid)
  # All reservations are tentative; cancel and rebuild to prevent stale bay slots.
  for c in contracts:emit('Coordinator','Vehicle:'+c['vehicle'],'CANCEL',c['job'],round=1)
  contracts.clear();unassigned.clear();clocks={v['id']:0. for v in d['vehicles']};bays=[0.]*d['bays']
  for j in ordered:auction(j,2)
 # Independent invariant check using final reservations, not auction state.
 assert len({c['job'] for c in contracts})==len(contracts)
 assert set(unassigned)|{c['job'] for c in contracts}=={j['id'] for j in d['jobs']}
 assert not (set(unassigned)&{c['job'] for c in contracts})
 for c in contracts:
  v=next(v for v in d['vehicles'] if v['id']==c['vehicle']);j=next(j for j in d['jobs'] if j['id']==c['job'])
  assert v['available'] and v['id'] not in excluded and not v['inspection_hold'] and not risks[v['id']]['risk_flag']
  assert j['weight_kg']<=v['capacity_kg'] and c['end']<=min(j['deadline_minutes'],v['shift_minutes'])
 for i,a in enumerate(contracts):
  for b in contracts[i+1:]:
   if a['vehicle']==b['vehicle']:assert a['end']<=b['start'] or b['end']<=a['start']
   if a['bay']==b['bay']:assert a['loading_end']<=b['start'] or b['loading_end']<=a['start']
 return dict(case=case,status='COMPLETE_REVIEW' if not unassigned else 'PARTIAL_REVIEW' if contracts else 'NO_CONTRACTS',contracts=contracts,initial_contracts=initial,unassigned=unassigned,events=events,risks=risks,reference_invariants_passed=True,fuel_litres=sum(c['fuel_litres'] for c in contracts),makespan_minutes=max((c['end'] for c in contracts),default=0),limitations='Single-process deterministic agent simulation; tentative contracts only, no real dispatch or global optimum claim. Generated data, frozen ML observations, dedicated trip and loading intervals; no driver model or live messages. Reauction all tentative tasks after withdrawal.')
