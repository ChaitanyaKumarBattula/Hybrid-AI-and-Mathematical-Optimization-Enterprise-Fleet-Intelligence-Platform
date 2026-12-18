import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_7 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/7/'+case).json()['inputs'];r=c.post('/api/hybrid/7/'+case,json=d)
 if case=='11':assert r.status_code==422;return
 assert r.status_code==200,r.text
 v=r.json()
 if case in ('08','09','10'):
  assert v['status']=='INFEASIBLE_PROVEN' and v['reference']['feasible_count']==0 and not v['assignment'];return
 assert v['status']=='FEASIBLE_REVIEW'
 assert {a['job'] for a in v['assignment']}=={j['id'] for j in d['jobs']}
 assert len(v['assignment'])==len(d['jobs'])
 for a in v['assignment']:
  j=next(j for j in d['jobs'] if j['id']==a['job']);veh=next(x for x in d['vehicles'] if x['id']==a['vehicle']);assert veh['available'] and j['weight_kg']<=veh['capacity_kg']
 for veh in d['vehicles']:
  assert v['vehicle_minutes'][veh['id']]<=veh['shift_minutes']
  assert v['vehicle_minutes'][veh['id']]==pytest.approx(sum(a['minutes'] for a in v['assignment'] if a['vehicle']==veh['id']))
 assert v['fuel_litres']==pytest.approx(sum(a['fuel'] for a in v['assignment']))
 assert v['objective']==pytest.approx(d['fuel_weight']*v['fuel_litres']+d['time_weight']*v['makespan_minutes'])
 hist=[x['objective'] for x in v['history'] if x['objective'] is not None];assert all(a>=b-1e-8 for a,b in zip(hist,hist[1:]))
 if case=='13':assert v['reference'] is None and v['optimality_gap_pct'] is None
 else:assert v['optimality_gap_pct']==pytest.approx(0,abs=1e-8)
 if case=='14':assert {a['vehicle'] for a in v['assignment']}=={'V3'}
 if case=='06':assert v['vehicle_minutes']['V1']<=100

def test_pages():
 assert 'Execute Hybrid AI' in c.get('/ai/7').text and '/ai/7/explain' in c.get('/ai/7').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/7/explain').text
 assert 'Genetic Algorithm' in c.get('/ai').text
 assert c.get('/api/hybrid/7/unknown').status_code==404
 assert c.get('/health').json()['release']=='V49'

def test_tradeoff():
 a=e.execute('01',e.config('01'));b=e.execute('03',e.config('03'));assert b['makespan_minutes']<a['makespan_minutes'] and b['fuel_litres']>a['fuel_litres']

def test_ml_effect():
 a=e.execute('01',e.config('01'));b=e.execute('15',e.config('15'));assert a['predictions'][0][0]['travel_minutes']==b['predictions'][0][0]['travel_minutes'];assert a['predictions'][0][0]['fuel']!=b['predictions'][0][0]['fuel']

def test_repeatability():
 d=e.config('03');assert e.execute('03',d)==e.execute('03',d)

def test_invalid():
 d=e.config('01');d['vehicles'][0]['available']=1;assert c.post('/api/hybrid/7/01',json=d).status_code==422
 d=e.config('01');d['jobs'][1]['id']=d['jobs'][0]['id'];assert c.post('/api/hybrid/7/01',json=d).status_code==422
