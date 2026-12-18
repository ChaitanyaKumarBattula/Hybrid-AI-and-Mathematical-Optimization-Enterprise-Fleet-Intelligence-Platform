"""Case-based disruption decision support. Generated case history; no learned CBR model.
The two supplied ML models produce similarity features. Never authorises dispatch.
"""
import copy, hashlib, json, math, random, functools
from pathlib import Path
from WEB_APP import models as ml
P=Path(__file__).parent
BASE=dict(incident_type='traffic_delay',severity=20,elapsed_delay_minutes=10,remaining_deadline_minutes=150,route_open=True,alternate_route_open=True,replacement_vehicle_available=True,extra_staff_available=True,reported_stop=False,distance_km=30,traffic_index=.3,historical_speed_kph=55,departure_hour=9,load_fraction=.65,vehicle_type='truck',weather='clear',road_type='urban',age_years=4,odometer_km=95000,days_since_service=20,engine_temp_c=88,vibration_mm_s=1.5,battery_voltage=12.7,fault_count=0,weekly_km=600)
TYPES=('traffic_delay','vehicle_warning','warehouse_delay','address_exception')
ACTIONS={
 'NOTIFY_AND_MONITOR':'Notify customer and review the predicted delay; no automatic dispatch.',
 'REQUEST_ALTERNATE_ROUTE':'Request a fresh route plan and human approval for the alternative.',
 'ARRANGE_INSPECTION':'Hold the vehicle for maintenance inspection; do not clear it for dispatch.',
 'REQUEST_SPARE_TRANSFER':'Request an inspected replacement vehicle and controlled cargo transfer.',
 'RESCHEDULE_LOADING':'Revise loading appointment and notify the shipment owner.',
 'REQUEST_EXTRA_STAFF':'Request additional warehouse staffing and obtain supervisor approval.',
 'ESCALATE':'Refer to the operations supervisor; no suitable historical resolution.',
 'SAFETY_HOLD':'Withhold from dispatch and refer for qualified human inspection.'}
WEIGHTS={ 'traffic_delay':(.25,.15,.50,.10), 'vehicle_warning':(.25,.10,.15,.50), 'warehouse_delay':(.40,.30,.20,.10)}
FEATURES=('severity','elapsed_delay','deadline_pressure','breakdown_probability')
THRESHOLD=.78
# Independent historical narratives/prototypes. Labels are authored simulated resolutions,
# not labels inferred by the retrieval algorithm. They are not field outcomes.
PROFILES=[
 ('traffic_delay','NOTIFY_AND_MONITOR',dict(severity=20,elapsed_delay_minutes=10,remaining_deadline_minutes=150,traffic_index=.3,historical_speed_kph=55)),
 ('traffic_delay','REQUEST_ALTERNATE_ROUTE',dict(severity=85,elapsed_delay_minutes=65,remaining_deadline_minutes=45,traffic_index=.95,historical_speed_kph=20,departure_hour=17)),
 ('vehicle_warning','ARRANGE_INSPECTION',dict(severity=25,elapsed_delay_minutes=15,remaining_deadline_minutes=140,engine_temp_c=94,days_since_service=50)),
 ('vehicle_warning','REQUEST_SPARE_TRANSFER',dict(severity=85,elapsed_delay_minutes=55,remaining_deadline_minutes=50,age_years=11,odometer_km=340000,days_since_service=110,engine_temp_c=105,vibration_mm_s=5.4,battery_voltage=11.4,fault_count=6,weekly_km=1900)),
 ('warehouse_delay','RESCHEDULE_LOADING',dict(severity=25,elapsed_delay_minutes=15,remaining_deadline_minutes=140)),
 ('warehouse_delay','REQUEST_EXTRA_STAFF',dict(severity=85,elapsed_delay_minutes=65,remaining_deadline_minutes=45))]
CASES=[('01','Minor traffic delay','Retrieve a comparable minor traffic disruption.'),('02','Severe peak traffic','Retrieve an alternative-route response.'),('03','Traffic — no alternative','Reject incompatible alternative-route precedents.'),('04','Road closed — alternative open','Only an alternate route may be proposed.'),('05','Minor vehicle warning','Retrieve an inspection response.'),('06','Severe vehicle warning','Retrieve spare-vehicle transfer response.'),('07','Severe warning — no spare','Reject spare transfer when resource unavailable.'),('08','Minor warehouse delay','Retrieve loading rescheduling response.'),('09','Severe warehouse backlog','Retrieve additional staffing response.'),('10','Warehouse — no extra staff','Reject staffing response when unavailable.'),('11','Unseen address exception','Abstain for an unsupported incident category.'),('12','Invalid observation','Reject negative elapsed delay.'),('13','Reported safety stop','Direct safety hold overrides historical retrieval.'),('14','Both roads closed','Abstain when no traffic resolution is feasible.'),('15','Novel traffic combination','Exercise low-similarity abstention.'),('16','Controlled traffic - free flow','Fixed severity, delay and deadline; compare Case 17.'),('17','Controlled traffic - congestion','Only ML01 journey observations change from Case 16.'),('18','Controlled vehicle - lower risk','Fixed severity, delay and deadline; compare Case 19.'),('19','Controlled vehicle - higher risk','Only ML05 vehicle observations change from Case 18.')]

def profile(i):
 kind,_,changes=PROFILES[i];return {**BASE,'incident_type':kind,**changes}
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 i={'01':0,'02':1,'03':1,'04':1,'05':2,'06':3,'07':3,'08':4,'09':5,'10':5,'18':2,'19':2}.get(case,0)
 d=profile(i)
 d.update({'03':{'alternate_route_open':False},'04':{'route_open':False},'07':{'replacement_vehicle_available':False},'10':{'extra_staff_available':False},'11':{'incident_type':'address_exception'},'12':{'elapsed_delay_minutes':-5},'13':{'reported_stop':True},'14':{'route_open':False,'alternate_route_open':False},'15':{'severity':5,'elapsed_delay_minutes':180,'remaining_deadline_minutes':1,'distance_km':150,'traffic_index':.99,'historical_speed_kph':20}}.get(case,{}))
 if case in ('16','17','18','19'):d.update(severity=50,elapsed_delay_minutes=35,remaining_deadline_minutes=50)
 if case=='17':d.update(traffic_index=.95,historical_speed_kph=20)
 if case=='19':d.update({k:profile(3)[k] for k in ('age_years','odometer_km','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage','fault_count','weekly_km')})
 return d

def validate(d):
 if not isinstance(d,dict) or set(d)!=set(BASE):raise ValueError('Exact operational fields required')
 if d['incident_type'] not in TYPES:raise ValueError('Unknown incident type')
 for k,v in BASE.items():
  if type(v) is bool and type(d[k]) is not bool:raise ValueError('Invalid '+k)
 for k,lo,hi in [('severity',0,100),('elapsed_delay_minutes',0,180),('remaining_deadline_minutes',1,2000)]:
  x=d[k]
  if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid '+k)
 for n in (1,5):ml.validate(n,{f['name']:d[f['name']] for f in ml.schema(n)})

def infer(d):
 evidence={}
 for n in (1,5):
  x={f['name']:d[f['name']] for f in ml.schema(n)}
  evidence[ml.mid(n)]={'inputs':x,'output':ml.run(n,x)}
 return evidence

def vector(d,e):
 t=e['ML01']['output']['travel_minutes'];p=e['ML05']['output']['probability']
 if not math.isfinite(t) or t<=0 or not math.isfinite(p) or not 0<=p<=1:raise RuntimeError('Invalid ML prediction')
 # Remaining deadline is time from now, so elapsed delay is not added again.
 return (d['severity']/100,d['elapsed_delay_minutes']/180,min(2,t/d['remaining_deadline_minutes'])/2,p)

def feasible(action,d):
 if action=='NOTIFY_AND_MONITOR':return d['route_open']
 if action=='REQUEST_ALTERNATE_ROUTE':return d['alternate_route_open']
 if action=='REQUEST_SPARE_TRANSFER':return d['replacement_vehicle_available']
 if action=='REQUEST_EXTRA_STAFF':return d['extra_staff_available']
 return action in ('ARRANGE_INSPECTION','RESCHEDULE_LOADING')

def compatibility_reason(action,d):
 if feasible(action,d):return 'Available for human review'
 return {'NOTIFY_AND_MONITOR':'Current road closed','REQUEST_ALTERNATE_ROUTE':'Alternative road unavailable','REQUEST_SPARE_TRANSFER':'Spare vehicle unavailable','REQUEST_EXTRA_STAFF':'Extra staffing unavailable'}.get(action,'Unsupported resolution')

def signature():
 # Record the exact artifacts used to construct historical similarity features.
 return {ml.mid(n):hashlib.sha256(ml.verify_artifact(n).read_bytes()).hexdigest() for n in (1,5)}

def build_history(path=P/'Historical_Cases.json'):
 rng=random.Random(601);rows=[]
 for i,(kind,action,_) in enumerate(PROFILES):
  for j in range(12):
   d=profile(i)
   d['severity']=max(0,min(100,d['severity']+rng.randint(-9,9)))
   d['elapsed_delay_minutes']=max(0,d['elapsed_delay_minutes']+rng.randint(-7,7))
   d['remaining_deadline_minutes']+=rng.randint(-10,10)
   d['distance_km']+=rng.randint(-5,5)
   d['traffic_index']=max(0,min(1,d['traffic_index']+rng.uniform(-.04,.04)))
   validate(d);e=infer(d)
   rows.append(dict(id=f'H{i+1:02}-{j+1:02}',incident_type=kind,resolution=action,observations=d,vector=list(vector(d,e)),model_evidence=e,outcome='Programmatically generated resolved-case narrative; not field observation'))
 path.write_text(json.dumps(dict(provenance='Seed 601; six authored resolution prototypes, twelve generated variations each; no demo queries copied into library; no measured intervention outcomes.',artifacts=signature(),features=FEATURES,records=rows),indent=2),encoding='utf-8')
 return rows

@functools.lru_cache(maxsize=1)
def history():
 d=json.loads((P/'Historical_Cases.json').read_text(encoding='utf-8'))
 if d['artifacts']!=signature() or tuple(d['features'])!=FEATURES:raise RuntimeError('Historical case feature provenance mismatch')
 return d['records']

def rank(query,kind,d,rows):
 w=WEIGHTS.get(kind);ranked=[]
 if w is None:return []
 for r in rows:
  if r['incident_type']!=kind:continue
  deltas=[abs(a-b) for a,b in zip(query,r['vector'])]
  contributions=[a*b for a,b in zip(w,deltas)]
  score=1-sum(contributions)
  ranked.append(dict(id=r['id'],resolution=r['resolution'],similarity=score,compatible=bool(feasible(r['resolution'],d)),compatibility_reason=compatibility_reason(r['resolution'],d),vector=r['vector'],weighted_distances=contributions))
 return sorted(ranked,key=lambda r:(-r['similarity'],r['id']))

def oracle(query,kind,d,rows):
 # Independent NumPy vector computation, explicit lexicographic tie break.
 import numpy as np
 candidates=[r for r in rows if r['incident_type']==kind and feasible(r['resolution'],d)]
 if not candidates:return None
 values=1-np.abs(np.asarray([r['vector'] for r in candidates])-np.asarray(query))@np.asarray(WEIGHTS[kind])
 idx=np.lexsort((np.asarray([r['id'] for r in candidates]),-values))[0]
 return candidates[int(idx)]['id'],float(values[idx])

def execute(case,d):
 config(case);validate(d);e=infer(d);q=vector(d,e);rows=history();kind=d['incident_type'];ranked=rank(q,kind,d,rows)
 compatible=[r for r in ranked if r['compatible']];best=compatible[0] if compatible else None
 reference=oracle(q,kind,d,rows)
 # Floating-point ties within 1e-12 are treated as equivalent retrieval scores.
 match=(best is None and reference is None) or (best is not None and reference is not None and abs(best['similarity']-reference[1])<1e-12)
 if not match:raise RuntimeError('Independent similarity reference mismatch')
 if d['reported_stop']:status='SAFETY_HOLD';action='SAFETY_HOLD';reason='Direct reported stop overrides all retrieved cases.'
 elif best is None:status='ESCALATED';action='ESCALATE';reason='No compatible historical case for this incident and current resources.'
 elif best['similarity']<THRESHOLD:status='ESCALATED';action='ESCALATE';reason='Best compatible similarity below configured review threshold.'
 else:status='RECOMMEND_REVIEW';action=best['resolution'];reason='Adapt highest-similarity compatible historical resolution; human review required.'
 return dict(case=case,status=status,recommendation=action,action_description=ACTIONS[action],reason=reason,query_vector=dict(zip(FEATURES,q)),weights=dict(zip(FEATURES,WEIGHTS.get(kind,()))),threshold=THRESHOLD,selected_case=best if status=='RECOMMEND_REVIEW' else None,best_compatible=best,top_cases=ranked[:5],eligible_count=len(compatible),incident_case_count=len(ranked),library_size=len(rows),reference_match=match,reference=reference,model_evidence=e,limitations='Generated resolved-case narratives, not real incident outcomes. Similarity threshold and weights are manually configured. Predictions are advisory; no automatic recovery, dispatch, safety clearance, or automatic retention. Human review required.')
