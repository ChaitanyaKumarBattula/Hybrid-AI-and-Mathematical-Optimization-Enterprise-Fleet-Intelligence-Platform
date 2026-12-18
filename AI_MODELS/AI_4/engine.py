"""Bounded finite-domain CSP; one shipment per driver and vehicle per planning wave."""
import copy, itertools, math
from WEB_APP import models as ml

def vehicle(id,kind,capacity,**kw):
 return dict(id=id,capacity_kg=capacity,available=True,inspection_hold=False,health={**dict(age_years=4,odometer_km=95000,days_since_service=20,engine_temp_c=88,vibration_mm_s=1.5,battery_voltage=12.7,fault_count=0,weekly_km=600,vehicle_type=kind),**kw})
def job(id,weight,travel,deadline,handling='standard',parcels=40):return dict(id=id,weight_kg=weight,travel_minutes=travel,deadline_minutes=deadline,handling_type=handling,parcel_count=parcels)
BASE=dict(jobs=[job('J1',650,45,150),job('J2',350,35,130,'fragile'),job('J3',1100,65,180,'pallet')],vehicles=[vehicle('V1','van',500),vehicle('V2','light_truck',1000),vehicle('V3','truck',1400),vehicle('V4','truck',1400)],drivers=[dict(id='D1',licences=['van','light_truck'],minutes_left=160,available=True),dict(id='D2',licences=['van','light_truck','truck'],minutes_left=220,available=True),dict(id='D3',licences=['truck'],minutes_left=190,available=True),dict(id='D4',licences=['van','light_truck','truck'],minutes_left=220,available=True)],staff_count=4,queue_length=2,departure_hour=9,depot_id='D01')
CASES=[('01','Normal dispatch','Three shipments; select distinct compatible driver and vehicle pairs.'),('02','Heavy shipment','Increase J1 payload; van and light truck cannot carry it.'),('03','Licence restriction','D1 can drive only vans.'),('04','Unavailable vehicle','V3 is unavailable.'),('05','Driver shift limit','D2 has only 25 minutes remaining.'),('06','Tight deadline','J1 deadline reduced to 20 minutes; partial assignment expected.'),('07','Loading congestion','One worker and long queue; loading predictions affect feasibility.'),('08','Inspection hold','V3 inspection hold excludes it regardless of ML output.'),('09','Deteriorating vehicle','V3 has elevated breakdown prediction; policy excludes flagged vehicles.'),('10','Insufficient resources','Only V1 and D1 remain available; partial assignment.'),('11','No feasible assignment','All vehicles unavailable.'),('12','Invalid payload','Negative shipment weight must be rejected.'),('13','Competing shipments','Five shipments compete for four driver/vehicle pairs.')]
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 d=copy.deepcopy(BASE);j,v,r=d['jobs'],d['vehicles'],d['drivers']
 if case=='02':j[0]['weight_kg']=1300
 if case=='03':r[0]['licences']=['van']
 if case=='04':v[2]['available']=False
 if case=='05':r[1]['minutes_left']=25
 if case=='06':j[0]['deadline_minutes']=20
 if case=='07':d.update(staff_count=1,queue_length=12)
 if case=='08':v[2]['inspection_hold']=True
 if case=='09':v[2]['health'].update(age_years=11,odometer_km=340000,days_since_service=110,engine_temp_c=105,vibration_mm_s=5.4,battery_voltage=11.4,fault_count=6,weekly_km=1900)
 if case=='10':
  for x in v[1:]+r[1:]:x['available']=False
 if case=='11':
  for x in v:x['available']=False
 if case=='12':j[0]['weight_kg']=-1
 if case=='13':j.extend([job('J4',250,30,100),job('J5',900,50,160)])
 return d

def num(x,lo,hi,integer=False):return type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi and (not integer or int(x)==x)
def validate(d):
 if not isinstance(d,dict) or set(d)!=set(BASE):raise ValueError('Exact top-level observation fields required')
 for k,maxn in [('jobs',5),('vehicles',4),('drivers',4)]:
  if not isinstance(d[k],list) or not 1<=len(d[k])<=maxn or any(not isinstance(x,dict) or not isinstance(x.get('id'),str) or not 1<=len(x['id'])<=24 for x in d[k]) or len({x['id'] for x in d[k]})!=len(d[k]):raise ValueError('Invalid or duplicate '+k)
 for k,lo,hi in [('staff_count',1,6),('queue_length',0,12),('departure_hour',0,23)]:
  if not num(d[k],lo,hi,True):raise ValueError('Invalid '+k)
 if d['depot_id'] not in ['D01','D02','D03','D04']:raise ValueError('Invalid depot')
 for j in d['jobs']:
  if set(j)!={'id','weight_kg','travel_minutes','deadline_minutes','handling_type','parcel_count'} or not num(j['weight_kg'],7,1400) or not num(j['travel_minutes'],1,600) or not num(j['deadline_minutes'],1,900) or not num(j['parcel_count'],1,395,True) or j['handling_type'] not in ['standard','pallet','fragile']:raise ValueError('Invalid shipment '+j['id'])
 for v in d['vehicles']:
  if set(v)!={'id','capacity_kg','available','inspection_hold','health'} or not num(v['capacity_kg'],100,1400) or type(v['available']) is not bool or type(v['inspection_hold']) is not bool:raise ValueError('Invalid vehicle '+v['id'])
  ml.validate(5,v['health'])
 for r in d['drivers']:
  if set(r)!={'id','licences','minutes_left','available'} or not num(r['minutes_left'],0,900) or type(r['available']) is not bool or not isinstance(r['licences'],list) or any(x not in ['van','light_truck','truck'] for x in r['licences']):raise ValueError('Invalid driver '+r['id'])

def solve(domains):
 # MRV ordering; maximise number assigned then minimise total predicted loading minutes.
 order=sorted(domains,key=lambda k:(len(domains[k]),k));best=[];bestkey=(0,0);visited=0
 def visit(i,usedv,usedd,rows,total):
  nonlocal best,bestkey,visited
  visited+=1
  if len(rows)+len(order)-i<bestkey[0]:return
  if i==len(order):
   key=(len(rows),-total)
   if key>bestkey:bestkey=key;best=list(rows)
   return
  for x in domains[order[i]]:
   if x['vehicle'] not in usedv and x['driver'] not in usedd:visit(i+1,usedv|{x['vehicle']},usedd|{x['driver']},rows+[x],total+x['loading_minutes'])
  visit(i+1,usedv,usedd,rows,total)
 visit(0,set(),set(),[],0);return best,visited

def oracle(domains):
 best=(0,0.)
 for xs in itertools.product(*([None]+v for v in domains.values())):
  a=[x for x in xs if x is not None]
  if len({x['vehicle'] for x in a})==len(a)==len({x['driver'] for x in a}):best=max(best,(len(a),-sum(x['loading_minutes'] for x in a)))
 return best

def execute(case,d):
 config(case);validate(d);health={v['id']:ml.run(5,v['health']) for v in d['vehicles']};loading=[];domains={j['id']:[] for j in d['jobs']};rejected=[]
 for j in d['jobs']:
  for v in d['vehicles']:
   kind=v['health']['vehicle_type'];why=[];pred=None
   if not v['available']:why.append('Vehicle unavailable')
   if v['inspection_hold']:why.append('Inspection hold')
   if health[v['id']]['risk_flag']:why.append('Illustrative ML05 risk hold')
   if j['weight_kg']>v['capacity_kg']:why.append('Payload exceeds capacity')
   if not why:
    f=dict(parcel_count=j['parcel_count'],total_weight_kg=j['weight_kg'],load_fraction=j['weight_kg']/v['capacity_kg'],staff_count=d['staff_count'],queue_length=d['queue_length'],departure_hour=d['departure_hour'],vehicle_type=kind,depot_id=d['depot_id'],handling_type=j['handling_type']);pred=ml.run(13,f)['loading_minutes'];pred=max(0.,pred);loading.append(dict(job=j['id'],vehicle=v['id'],features=f,loading_minutes=pred));duration=pred+j['travel_minutes']
    if duration>j['deadline_minutes']:why.append('Predicted loading plus travel exceeds deadline')
   for r in d['drivers']:
    reasons=list(why)
    if not r['available']:reasons.append('Driver unavailable')
    if kind not in r['licences']:reasons.append('Licence mismatch')
    if pred is not None and pred+j['travel_minutes']>r['minutes_left']:reasons.append('Remaining shift exceeded')
    if reasons:rejected.append(dict(job=j['id'],vehicle=v['id'],driver=r['id'],reasons=reasons))
    else:domains[j['id']].append(dict(job=j['id'],vehicle=v['id'],driver=r['id'],loading_minutes=pred,total_minutes=pred+j['travel_minutes']))
 a,n=solve(domains);ref=oracle(domains);total=sum(x['loading_minutes'] for x in a);match=len(a)==ref[0] and abs(total+ref[1])<1e-7
 if not match:raise RuntimeError('Independent enumeration disagreement')
 return dict(case=case,status='COMPLETE' if len(a)==len(d['jobs']) else 'PARTIAL' if a else 'INFEASIBLE',assignments=sorted(a,key=lambda x:x['job']),unassigned=[j for j in domains if j not in {x['job'] for x in a}],assigned_count=len(a),total_loading_minutes=total,search_nodes=n,reference_match=match,domains=domains,rejected=rejected,model_evidence={'ML05':[{ 'vehicle':v['id'],'features':v['health'],'output':health[v['id']]} for v in d['vehicles']],'ML13':loading},limitations='Generated planning-wave observations; one job per driver and vehicle, no actual dispatch. ML05 threshold is illustrative exclusion policy, not certified safety; ML13 estimates are not guarantees. Travel minutes supplied directly. No loading-bay concurrency or return travel model. Exact optimum only within this bounded wave and frozen inputs.')
