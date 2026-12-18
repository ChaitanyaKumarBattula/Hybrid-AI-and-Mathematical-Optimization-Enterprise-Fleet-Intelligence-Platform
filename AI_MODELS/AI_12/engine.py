"""Finite deterministic adversarial contingency tree. Loss-minimising planner, loss-maximising nature."""
import math
from WEB_APP import models as ml
CASES=[('01','Normal contingency','All three strategies and four adverse events.'),('02','Road closure only','Worst-case road closure.'),('03','Vehicle breakdown only','Worst-case breakdown.'),('04','Depot outage only','Worst-case depot outage.'),('05','Severe congestion only','Worst-case congestion.'),('06','No spare vehicle','Transfer unavailable.'),('07','No alternate road','Diversion unavailable.'),('08','Tight deadline','Increased lateness losses.'),('09','High fuel priority','Increase fuel weight.'),('10','Older vehicle','Change fuel and health observations.'),('11','Invalid distance','Reject invalid model input.'),('12','Safety hold','No dispatch permitted.'),('13','No disruptions','Nominal scenario only.'),('14','No recovery resources','No spare or diversion.'),('15','High health risk','Change health observations.')]
EVENTS=('none','closure','breakdown','depot','congestion')
STRATEGIES=('standard','reserve_spare','prebook_diversion','hold')
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 a=ml.defaults(1);a.update(distance_km=24.,traffic_index=.3,historical_speed_kph=55.,vehicle_type='light_truck');b=ml.defaults(4);b.update(a);b['vehicle_age_years']=5
 c=ml.defaults(5);c.update(vehicle_type=a['vehicle_type'],age_years=5,days_since_service=30,engine_temp_c=85.,vibration_mm_s=1.8,fault_count=0)
 d=dict(travel=a,fuel=b,health=c,events=list(EVENTS),spare=True,diversion=True,safety_hold=False,deadline=100.,fuel_weight=2.,time_weight=1.,late_weight=3.,risk_weight=30.,hold_loss=240.,secondary_delay=20.)
 if case in ('02','03','04','05'):d['events']=[EVENTS[int(case)-1]]
 if case=='06':d['spare']=False
 if case=='07':d['diversion']=False
 if case=='08':d['deadline']=45.
 if case=='09':d['fuel_weight']=20.
 if case=='10':d['fuel']['vehicle_age_years']=12;d['health']['age_years']=12
 if case=='11':d['travel']['distance_km']=-1
 if case=='12':d['safety_hold']=True
 if case=='13':d['events']=['none']
 if case=='14':d.update(spare=False,diversion=False)
 if case=='15':d['health'].update(engine_temp_c=110.,vibration_mm_s=6.,fault_count=4,days_since_service=115)
 return d
def validate(d):
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact contingency fields required')
 for k in ('spare','diversion','safety_hold'):
  if type(d[k]) is not bool:raise ValueError('Invalid '+k)
 for k,lo,hi in [('deadline',1,1000),('fuel_weight',0,50),('time_weight',0,20),('late_weight',0,50),('risk_weight',0,500),('hold_loss',1,5000),('secondary_delay',0,120)]:
  if type(d[k]) not in (int,float) or not math.isfinite(d[k]) or not lo<=d[k]<=hi:raise ValueError('Invalid '+k)
 if not isinstance(d['events'],list) or not d['events'] or any(not isinstance(x,str) or x not in EVENTS for x in d['events']) or len(set(d['events']))!=len(d['events']):raise ValueError('Invalid event set')
 for n,k in ((1,'travel'),(4,'fuel'),(5,'health')):ml.validate(n,d[k])
 if any(d['fuel'][k]!=v for k,v in d['travel'].items()) or d['health']['vehicle_type']!=d['travel']['vehicle_type'] or d['health']['age_years']!=d['fuel']['vehicle_age_years']:raise ValueError('Conflicting shared observations')
def solve(d,t,f,p):
 # Four plies: planner preparation, nature event, planner recourse, nature extra delay.
 # Delays, multipliers and costs are authored stress assumptions, not field predictions.
 strategies=['hold'] if d['safety_hold'] else ['hold','standard']+(['reserve_spare'] if d['spare'] else [])+(['prebook_diversion'] if d['diversion'] else [])
 def responses(s,e):
  if s=='hold':return ['hold']
  out=['hold']
  if e not in ('closure','breakdown','depot'):out.insert(0,'continue')
  if e=='depot':out.insert(0,'wait_depot')
  if e in ('closure','congestion') and d['diversion']:out.insert(0,'divert')
  if e=='breakdown' and d['spare']:out.insert(0,'transfer')
  return out
 def loss(s,e,r,z):
  prep={'standard':0,'reserve_spare':18,'prebook_diversion':12,'hold':0}[s]
  if r=='hold':return prep+d['hold_loss']
  delay={'continue':45 if e=='congestion' else 0,'wait_depot':65,'divert':12 if s=='prebook_diversion' else 48,'transfer':10 if s=='reserve_spare' else 70}[r]
  fuel_factor={'continue':1.15 if e=='congestion' else 1.,'wait_depot':1.05,'divert':1.25,'transfer':1.15}[r]
  duration=t+delay+z;litres=f*fuel_factor
  exposure=p*(.25 if r=='transfer' else .65 if s=='reserve_spare' else 1.)
  return prep+d['time_weight']*duration+d['fuel_weight']*litres+d['late_weight']*max(0,duration-d['deadline'])+d['risk_weight']*exposure
 def children(path):
  if len(path)==0:return strategies
  if len(path)==1:return d['events']
  if len(path)==2:return responses(*path)
  if len(path)==3:return [0,d['secondary_delay']] if path[1]!='none' and d['secondary_delay'] else [0]
  return []
 stats={'nodes':0,'leaves':0,'cutoffs':0}; selected=[None]
 def ab(path,alpha,beta):
  stats['nodes']+=1
  if len(path)==4:stats['leaves']+=1;return loss(*path)
  minimizing=len(path)%2==0;v=math.inf if minimizing else -math.inf
  for x in children(path):
   q=ab(path+(x,),alpha,beta)
   if not path and q<v:selected[0]=x
   v=min(v,q) if minimizing else max(v,q)
   if minimizing:beta=min(beta,v)
   else:alpha=max(alpha,v)
   if alpha>=beta:stats['cutoffs']+=1;break
  return v
 val=ab((),-math.inf,math.inf)
 # Independent exhaustive nested enumeration of the same terminal loss model.
 rows=[];leaf_count=0
 for s in strategies:
  events=[]
  for e in d['events']:
   choices=[]
   for r in responses(s,e):
    zs=[0,d['secondary_delay']] if e!='none' and d['secondary_delay'] else [0]
    vals=[loss(s,e,r,z) for z in zs];leaf_count+=len(vals);choices.append({'response':r,'worst_loss':max(vals)})
   best=min(choices,key=lambda x:x['worst_loss']);events.append({'event':e,**best,'responses':choices})
  worst=max(events,key=lambda x:x['worst_loss']);rows.append({'strategy':s,'worst_loss':worst['worst_loss'],'worst_event':worst['event'],'events':events})
 best=next(x for x in rows if x['strategy']==selected[0]);assert math.isclose(val,min(x['worst_loss'] for x in rows),abs_tol=1e-8) and math.isclose(val,best['worst_loss'],abs_tol=1e-8)
 return dict(status='SAFETY_HOLD' if d['safety_hold'] else 'HOLD_REVIEW' if best['strategy']=='hold' else 'CONTINGENCY_REVIEW',strategy=best['strategy'],worst_event=best['worst_event'],worst_loss=val,reference_loss=best['worst_loss'],reference_match=True,search=stats,exhaustive_leaves=leaf_count,strategies=rows)
def execute(case,d):
 config(case);validate(d);t=ml.run(1,d['travel'])['travel_minutes'];f=ml.run(4,d['fuel'])['fuel_litres'];p=ml.run(5,d['health'])['probability']
 if not all(math.isfinite(x) for x in (t,f,p)) or t<=0 or f<0 or not 0<=p<=1:raise ValueError('Invalid model prediction')
 return dict(travel_minutes=t,fuel_litres=f,breakdown_probability=p,**solve(d,t,f,p))
