"""Illustrative maintenance decision support; no real dispatch authorisation."""
from WEB_APP import models as ml
import math
MODELS={5:'7-day breakdown probability',6:'Telemetry anomaly (experimental)',10:'Survival estimate',16:'Trip fuel anomaly (advisory)',20:'Fault posterior (advisory)'}
MAP={5:('age_years','odometer_km','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage','fault_count','weekly_km','vehicle_type'),6:('engine_temp_c','vibration_mm_s','battery_voltage','brake_events_per_100km','idle_fraction','rpm_variation','fuel_rate_lph'),10:('age_years','odometer_km','days_since_service','engine_temp_c','vibration_mm_s','battery_voltage','weekly_km'),16:('fuel_per_100km','distance_km','traffic_index','historical_speed_kph','load_fraction','vehicle_age_years','gradient_pct','truck'),20:('overdue_service','high_temperature','high_vibration','low_voltage','warning_light','power_loss')}
DEFAULT=dict(age_years=4,odometer_km=95000,days_since_service=20,engine_temp_c=88,vibration_mm_s=1.5,battery_voltage=12.7,fault_count=0,weekly_km=600,vehicle_type='truck',brake_events_per_100km=3,idle_fraction=.15,rpm_variation=100,fuel_rate_lph=8,fuel_per_100km=28,distance_km=80,traffic_index=.3,historical_speed_kph=55,load_fraction=.6,gradient_pct=1,warning_light=0,power_loss=0,inspection_hold=0)
# Last-trip fuel and recent telemetry are separate observations, not interchangeable.
CASES=[('01','Routine inspection','Normal observations; baseline for comparisons.',{}),('02','High utilisation','High weekly mileage and heavy load.',dict(weekly_km=1900,load_fraction=.95)),('03','Aging fleet','Older vehicle and high mileage.',dict(age_years=11,odometer_km=340000)),('04','Service overdue','Policy service interval exceeded.',dict(days_since_service=100)),('05','Thermal warning','Elevated temperature and warning light.',dict(engine_temp_c=105,warning_light=1)),('06','Vibration warning','High vibration and fault history.',dict(vibration_mm_s=5.4,fault_count=6)),('07','Battery concern','Low resting battery voltage.',dict(battery_voltage=11.4)),('08','Fuel anomaly','Abnormally high last-trip fuel use.',dict(fuel_per_100km=65)),('09','Multiple deterioration signals','Age, service, thermal and vibration concerns.',dict(age_years=11,odometer_km=340000,days_since_service=110,engine_temp_c=105,vibration_mm_s=5.4,battery_voltage=11.4,fault_count=6,weekly_km=1900)),('10','Reported power loss','Explicit observed operational stop signal.',dict(power_loss=1)),('11','Inspection hold','Human inspection hold overrides predictions.',dict(inspection_hold=1)),('13','Extreme fuel reading','Policy review even when LOF does not flag the reading.',dict(fuel_per_100km=105)),('12','Invalid sensor reading','Out-of-domain voltage must be rejected.',dict(battery_voltage=0))]
POLICY={'service_interval_days':90,'thermal_indicator_c':100,'vibration_indicator_mm_s':4.5,'low_voltage_indicator_v':11.8,'short_survival_days':30,'fault_posterior_review':.6,'fuel_review_l_per_100km':80}
LABELS={'GREEN':'No policy alert; routine review','BLUE':'Monitor advisory signals','AMBER':'Maintenance inspection requested','RED':'Withhold in simulation; human review required'}
def config(case):
 for i,t,desc,delta in CASES:
  if i==case:return {**DEFAULT,**delta}
 raise ValueError('Unknown scenario')
def fields():
 result=[]
 for k,v in DEFAULT.items():
  if k in ('warning_light','power_loss','inspection_hold'):result.append(dict(name=k,type='integer',min=0,max=1,default=v));continue
  refs=[f for n in MODELS for f in ml.schema(n) if f['name']==k or (k=='age_years' and f['name']=='vehicle_age_years')]
  if not refs:raise RuntimeError('No schema for '+k)
  if refs[0]['type']=='choice':result.append(dict(name=k,type='choice',choices=refs[0]['choices'],default=v))
  else:result.append(dict(name=k,type='number',min=max(f['min'] for f in refs),max=min(f['max'] for f in refs),default=v))
 return result
def map_features(d):
 if set(d)!=set(DEFAULT):raise ValueError('Supply exactly the vehicle observation fields')
 for f in fields():
  k=f['name'];v=d[k]
  if f['type']=='choice':
   if v not in f['choices']:raise ValueError('Invalid '+k)
  elif type(v) not in (int,float) or not math.isfinite(v) or not f['min']<=v<=f['max'] or (f['type']=='integer' and int(v)!=v):raise ValueError('Invalid '+k+'; outside shared model range')
 for k in ('fault_count','days_since_service'):
  if int(d[k])!=d[k]:raise ValueError(k+' must be whole number')
 extra=dict(vehicle_age_years=d['age_years'],truck=int(d['vehicle_type']=='truck'),overdue_service=int(d['days_since_service']>=POLICY['service_interval_days']),high_temperature=int(d['engine_temp_c']>=POLICY['thermal_indicator_c']),high_vibration=int(d['vibration_mm_s']>=POLICY['vibration_indicator_mm_s']),low_voltage=int(d['battery_voltage']<=POLICY['low_voltage_indicator_v']))
 full={**d,**extra};return {n:ml.validate(n,{k:full[k] for k in MAP[n]}) for n in MODELS}
def decide(d,p):
 # Fixed, transparent demonstration policy; no calibrated fusion of probabilities.
 rules=[]
 def rule(id,level,condition,description):rules.append(dict(id=id,level=level,triggered=bool(condition),description=description))
 rule('R01','RED',d['inspection_hold']==1,'Human inspection hold is active')
 rule('R02','RED',d['power_loss']==1,'Reported power loss')
 rule('R03','AMBER',d['warning_light']==1,'Reported warning light')
 rule('R04','AMBER',d['days_since_service']>=POLICY['service_interval_days'],'Illustrative service interval reached')
 rule('R05','AMBER',p[5]['risk_flag'],'ML05 exceeds its saved validation threshold')
 rule('R06','AMBER',p[10]['median_survival_days'] is not None and p[10]['median_survival_days']<=POLICY['short_survival_days'],'ML10 median survival at most 30 days')
 rule('R07','BLUE',p[6]['anomaly_flag'],'ML06 experimental telemetry anomaly')
 rule('R08','BLUE',p[16]['anomaly_flag'],'ML16 advisory fuel anomaly')
 rule('R09','BLUE',p[20]['most_likely_fault']!='normal' and max(p[20]['probabilities'].values())>=POLICY['fault_posterior_review'],'ML20 advisory fault posterior above policy cutoff')
 rule('R10','AMBER',d['engine_temp_c']>=POLICY['thermal_indicator_c'] or d['vibration_mm_s']>=POLICY['vibration_indicator_mm_s'] or d['battery_voltage']<=POLICY['low_voltage_indicator_v'],'Illustrative sensor review threshold reached')
 rule('R11','AMBER',d['fuel_per_100km']>=POLICY['fuel_review_l_per_100km'],'Illustrative extreme fuel reading review, independent of LOF')
 rank={'GREEN':0,'BLUE':1,'AMBER':2,'RED':3};level=max(['GREEN']+[r['level'] for r in rules if r['triggered']],key=rank.get)
 return level,rules
def execute(case,d):
 config(case); features=map_features(d);p={n:ml.run(n,features[n]) for n in MODELS};level,rules=decide(d,p)
 return dict(case=case,inputs=d,decision=level,recommendation=LABELS[level],rules=rules,policy=POLICY,model_evidence={ml.mid(n):{'purpose':MODELS[n],'features':features[n],'output':p[n]} for n in MODELS},limitations='Generated independent model datasets; shared snapshot is a designed compatibility fixture, not linked fleet records. Survival median is not guaranteed remaining life. Thresholds are illustrative, not manufacturer limits. Advisory models never independently authorise or prohibit real dispatch. No real safety certification or maintenance action.')
