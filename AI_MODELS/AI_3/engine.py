"""Shipment prioritisation: zero-order Sugeno fuzzy inference, advisory only."""
import math,itertools
from WEB_APP import models as ml
MODELS={2:'Late-delivery risk',9:'First-attempt failure risk',14:'Cancellation risk',8:'Customer segment (context only)'}
DEFAULT={}
for n in MODELS:
 for f in ml.schema(n):DEFAULT.setdefault(f['name'],f['default'])
DEFAULT.update(distance_km=60,traffic_index=.3,historical_speed_kph=55,departure_hour=9,load_fraction=.6,available_minutes=180,stops_before=1,loading_delay_minutes=15,vehicle_type='truck',weather='clear',road_type='urban',prior_failed_fraction=.1,address_quality=.95,appointment_confirmed=1,delivery_channel='residential',parcel_weight_kg=5,order_value_inr=5000,promised_wait_hours=24,prior_cancel_fraction=.1,stock_availability=1,order_hour=8,customer_tenure_days=365,payment_confirmed=1,channel='app',payment_method='prepaid',priority='standard',orders_90d=20,recency_days=5,mean_order_value_inr=5000,mean_weight_kg=5,urgent_fraction=.2,return_fraction=.05,customer_importance=.5)
CASES=[('01','Routine shipment','Ordinary shipment with ample time.',{}),('02','Tight deadline','Short available time.',{'available_minutes':35}),('03','Congested journey','Slow road and high traffic.',{'traffic_index':.95,'historical_speed_kph':22,'available_minutes':70}),('04','High-value order','High declared order value.',{'order_value_inr':50000}),('05','Contract customer','Explicit business importance, not cluster number.',{'customer_importance':1}),('06','Urgent order','Urgent service commitment.',{'priority':'urgent','available_minutes':45}),('07','Address uncertainty','Poor address and no appointment.',{'address_quality':.1,'appointment_confirmed':0,'prior_failed_fraction':.7}),('08','Cancellation exposure','Long wait and cancellation history.',{'promised_wait_hours':110,'prior_cancel_fraction':.9}),('09','Unavailable stock','Hold independently of fuzzy score.',{'stock_availability':0}),('10','Payment pending','Hold for payment review.',{'payment_confirmed':0}),('11','Multiple pressures','Urgency, congestion and important customer.',{'available_minutes':25,'traffic_index':.95,'historical_speed_kph':22,'customer_importance':1,'order_value_inr':50000,'priority':'urgent'}),('12','Invalid observation','Reject invalid traffic fraction.',{'traffic_index':1.5}),('13','Competing shipments','Rank five shipments; blocked shipment remains on hold.',{})]
MAP={n:[f['name'] for f in ml.schema(n)] for n in MODELS}
def fields():
 out=[]
 for k,v in DEFAULT.items():
  if k=='customer_importance':out.append(dict(name=k,type='number',min=0,max=1,default=v));continue
  fs=[f for n in MODELS for f in ml.schema(n) if f['name']==k]; f=dict(fs[0]);f['default']=v
  if f['type']=='choice':f['choices']=sorted(set.intersection(*(set(x['choices']) for x in fs)))
  else:f.update(min=max(x['min'] for x in fs),max=min(x['max'] for x in fs))
  out.append(f)
 return out
def config(case):
 for i,t,desc,delta in CASES:
  if i==case:return {**DEFAULT,**delta}
 raise ValueError('Unknown scenario')
def memberships(x):
 if not 0<=x<=1:raise ValueError('Fuzzy input outside [0,1]')
 return {'low':max(0,1-2*x),'medium':1-abs(2*x-1),'high':max(0,2*x-1)}
def fuzzy(inputs):
 # Product firing, singleton consequent; full Cartesian rule coverage.
 mem={k:memberships(v) for k,v in inputs.items()}; rules=[]; levels={'low':0,'medium':.5,'high':1}; weights={'urgency':.45,'late_risk':.30,'importance':.15,'value':.10}
 for terms in itertools.product(levels,repeat=len(inputs)):
  antecedent=dict(zip(inputs,terms)); strength=math.prod(mem[k][v] for k,v in antecedent.items()); consequent=min(100,100*sum(weights[k]*levels[v] for k,v in antecedent.items())+(8 if antecedent['urgency']=='high' and antecedent['late_risk']=='high' else 0));
  if strength>0:rules.append(dict(antecedent=antecedent,strength=strength,consequent=consequent))
 score=sum(r['strength']*r['consequent'] for r in rules)/sum(r['strength'] for r in rules)
 return score,mem,rules

def single(d):
 if set(d)!=set(DEFAULT):raise ValueError('Supply exactly the shipment observation fields')
 if type(d['customer_importance']) not in (int,float) or not math.isfinite(d['customer_importance']) or not 0<=d['customer_importance']<=1:raise ValueError('Invalid customer importance')
 for k in ['departure_hour','order_hour','stops_before','orders_90d','customer_tenure_days']:
  if type(d[k]) not in (int,float) or not math.isfinite(d[k]) or int(d[k])!=d[k]:raise ValueError(k+' must be whole number')
 features={n:ml.validate(n,{k:d[k] for k in MAP[n]}) for n in MODELS};p={n:ml.run(n,features[n]) for n in MODELS}
 inputs={'urgency':max(1-min(d['available_minutes']/240,1),.75 if d['priority']=='urgent' else 0),'late_risk':p[2]['probability'],'importance':d['customer_importance'],'value':min(d['order_value_inr']/50000,1)}
 score,mem,rules=fuzzy(inputs);level='CRITICAL' if score>=75 else 'HIGH' if score>=55 else 'MEDIUM' if score>=30 else 'LOW';holds=[];advice=[]
 if d['stock_availability']<1:holds.append('Confirm stock availability')
 if not d['payment_confirmed']:holds.append('Review payment status')
 if p[9]['risk_flag']:advice.append('Verify address and appointment before dispatch')
 if p[14]['risk_flag']:advice.append('Contact customer about cancellation exposure')
 return dict(score=score,priority=level,status='HOLD' if holds else 'REVIEW',holds=holds,advice=advice,fuzzy_inputs=inputs,memberships=mem,active_rules=rules,model_evidence={ml.mid(n):dict(purpose=MODELS[n],features=features[n],output=p[n]) for n in MODELS})
def execute(case,d):
 config(case);result=single(d);result['case']=case
 if case=='13':
  rows=[dict(shipment='S01',**result)]+[dict(shipment='S'+str(j).zfill(2),**single(config(c))) for j,c in enumerate(['02','06','09','11'],2)];result['ranking']=[{k:r[k] for k in ['shipment','score','priority','status','holds']} for r in sorted(rows,key=lambda r:(r['status']=='HOLD',-r['score'],r['shipment']))]
 result['limitations']='Generated independent datasets; not calibrated joint probabilities. Only ML02 directly feeds fuzzy score. ML09 and ML14 trigger mitigation advice; ML08 is context only, not an ordinal importance score. Illustrative policy and weights; no dispatch execution. Stock and payment holds override ranking eligibility.'
 return result
