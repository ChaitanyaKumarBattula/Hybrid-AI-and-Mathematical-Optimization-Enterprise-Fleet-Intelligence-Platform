"""Exact Bayesian scenario reasoning, not a calibrated joint risk forecast."""
import itertools, math
from WEB_APP import models as ml
IDS=(2,5,9,14)
NAMES=('late_delivery','breakdown','first_attempt_failure','cancellation')
CASES=[
('01','Reference shipment','No additional report'),
('02','Escalation received','Positive independent report'),
('03','All-clear report','Negative independent report'),
('04','Peak traffic','Change shared traffic and speed'),
('05','Tight delivery deadline','Less available travel time'),
('06','Vehicle health warning','Change health observations'),
('07','Poor address','Address quality and failed history'),
('08','Confirmed appointment','Customer appointment confirmed'),
('09','Stock shortage','Reduced stock availability'),
('10','Payment pending','Payment confirmation removed'),
('11','Combined disruptions','Traffic, health, stock and address'),
('12','Safety hold','Explicit human safety hold'),
('13','Missing independent report','Unknown report; no evidence update'),
('14','Invalid distance','Reject invalid shared distance'),
('15','Conflicting vehicle observations','Reject inconsistent shared observations')]
def config(case):
 if case not in {x[0] for x in CASES}: raise ValueError('Unknown scenario')
 d={f'ML{n:02}':ml.defaults(n) for n in IDS}
 d['ML05']['vehicle_type']=d['ML02']['vehicle_type']
 d['ML14']['distance_km']=d['ML02']['distance_km']
 d.update(report='unknown',safety_hold=False)
 if case=='02':d['report']='alert'
 if case=='03':d['report']='clear'
 if case in ('04','11'):
  for k in ('ML02','ML09'):d[k]['traffic_index']=.95
  d['ML02']['historical_speed_kph']=25
 if case=='05':d['ML02']['available_minutes']=20
 if case in ('06','11'):d['ML05'].update(age_years=11,odometer_km=340000,days_since_service=110,engine_temp_c=105,vibration_mm_s=5.4,battery_voltage=11.4,fault_count=6,weekly_km=1900)
 if case in ('07','11'):d['ML09'].update(address_quality=.1,prior_failed_fraction=.8)
 if case=='08':d['ML09']['appointment_confirmed']=1
 if case in ('09','11'):d['ML14']['stock_availability']=.1
 if case=='10':d['ML14']['payment_confirmed']=0
 if case=='12':d['safety_hold']=True
 if case=='14':d['ML02']['distance_km']=-1
 if case=='15':d['ML05']['vehicle_type']='van'
 return d
def validate(d):
 if not isinstance(d,dict) or set(d)!=set(config('01')):raise ValueError('Exact input fields required')
 if d['report'] not in ('unknown','alert','clear') or type(d['safety_hold']) is not bool:raise ValueError('Invalid report or hold')
 for n in IDS:ml.validate(n,d[f'ML{n:02}'])
 for k in ('distance_km','traffic_index','departure_hour','weather','road_type','vehicle_type'):
  if d['ML02'][k]!=d['ML09'][k]:raise ValueError('Shared observation mismatch: '+k)
 if d['ML02']['vehicle_type']!=d['ML05']['vehicle_type'] or d['ML02']['distance_km']!=d['ML14']['distance_km']:raise ValueError('Shared vehicle/distance mismatch')
def infer(probs,report):
 # Illustrative conditional probability of an independent alert given count of adverse events.
 cpt=(.05,.55,.75,.90,.97)
 rows=[]
 for bits in itertools.product((0,1),repeat=4):
  prior=math.prod(q if b else 1-q for q,b in zip(probs,bits))
  likelihood=1 if report=='unknown' else cpt[sum(bits)] if report=='alert' else 1-cpt[sum(bits)]
  rows.append(dict(events=list(bits),prior=prior,likelihood=likelihood,weight=prior*likelihood))
 z=sum(r['weight'] for r in rows)
 for r in rows:r['posterior']=r['weight']/z
 return rows,z
def execute(case,d):
 config(case);validate(d)
 predictions={f'ML{n:02}':ml.run(n,d[f'ML{n:02}']) for n in IDS}
 probs=[predictions[f'ML{n:02}']['probability'] for n in IDS]
 if not all(math.isfinite(q) and 0<=q<=1 for q in probs):raise RuntimeError('Invalid model probability')
 rows,z=infer(probs,d['report'])
 marginal={name:sum(r['posterior'] for r in rows if r['events'][i]) for i,name in enumerate(NAMES)}
 any_risk=sum(r['posterior'] for r in rows if sum(r['events'])>=1)
 multi=sum(r['posterior'] for r in rows if sum(r['events'])>=2)
 # Independent analytical complement of zero-event probability under the declared model.
 zero=math.prod(1-q for q in probs)
 l0={'unknown':1,'alert':.05,'clear':.95}[d['report']]
 reference=1-zero*l0/z
 assert abs(reference-any_risk)<1e-10 and abs(sum(r['posterior'] for r in rows)-1)<1e-10
 status='SAFETY_HOLD' if d['safety_hold'] else 'ESCALATE_REVIEW' if multi>=.5 else 'INTERVENTION_REVIEW' if any_risk>=.5 else 'MONITOR'
 actions={'late_delivery':'Review deadline and route','breakdown':'Arrange qualified vehicle inspection','first_attempt_failure':'Confirm address and appointment','cancellation':'Review stock and customer contact'}
 return dict(case=case,status=status,model_predictions=predictions,prior_any=1-zero,posterior_any=any_risk,posterior_multiple=multi,posterior_marginals=marginal,evidence_probability=z,states=rows,reference_matched=True,recommended_reviews=[actions[k] for k in sorted(marginal,key=marginal.get,reverse=True)],limitations='Independent Bernoulli scenario priors from differently trained models; no common horizon or joint calibration established. Authored alert likelihoods and thresholds; report must be independent of model inputs conditional on latent events. No causal or real-world probability claim. Human review only.')
