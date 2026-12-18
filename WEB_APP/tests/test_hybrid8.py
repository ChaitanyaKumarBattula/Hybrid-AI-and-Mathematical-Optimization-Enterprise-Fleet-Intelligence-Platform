import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_8 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_scenario(case):
 d=c.get('/api/hybrid/8/'+case).json()['inputs'];res=c.post('/api/hybrid/8/'+case,json=d)
 if case=='09':assert res.status_code==422;return
 assert res.status_code==200;v=res.json()
 if case in ('06','07','08','13','15'):
  assert v['status']=='INFEASIBLE_PROVEN' and not v['route']
  if case in ('06','08','15'):assert v['reference']['feasible_count']==0
  else:assert v['reason']
  return
 assert v['status']=='FEASIBLE_REVIEW';assert v['route'][0]==v['route'][-1]=='Depot';assert sorted(v['route'][1:-1])==sorted(s['id'] for s in d['stops']);assert len(v['legs'])==len(d['stops'])+1
 assert all(a+'>'+b not in d['blocked_arcs'].split(',') for a,b in zip(v['route'],v['route'][1:]))
 assert v['total_minutes']==pytest.approx(sum(p['travel_minutes'] for p in v['legs'])+sum(s['service_minutes'] for s in d['stops']));assert v['total_minutes']<=d['shift_minutes']
 assert v['fuel_litres']==pytest.approx(sum(p['fuel_litres'] for p in v['legs']));assert v['objective']==pytest.approx(d['time_weight']*v['total_minutes']+d['fuel_weight']*v['fuel_litres'])
 history=[x['objective'] for x in v['history'] if x['objective'] is not None];assert all(a>=b-1e-9 for a,b in zip(history,history[1:]))
 if case=='11':assert v['reference'] is None and v['optimality_gap_pct'] is None;assert v['objective']<v['greedy']['objective']
 else:assert v['optimality_gap_pct']==pytest.approx(0,abs=1e-8)
def test_pages():
 s=c.get('/ai/8').text;assert 'Execute Hybrid AI' in s and 'Reload Demo Data' in s and '/ai/8/explain' in s
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/8/explain').text;assert 'Ant Colony Optimisation' in c.get('/ai').text;assert c.get('/api/hybrid/8/unknown').status_code==404;assert c.get('/health').json()['release']=='V49'
def test_closure():
 a=e.execute('01',e.config('01'));b=e.execute('04',e.config('04'));assert a['route']!=b['route'];assert b['predictions'][1][2] is None;assert b['objective']<b['greedy']['objective']
def test_ml_effect():
 a=e.execute('01',e.config('01'));b=e.execute('14',e.config('14'));assert a['predictions'][0][1]['travel_minutes']==b['predictions'][0][1]['travel_minutes'];assert a['predictions'][0][1]['fuel_litres']!=b['predictions'][0][1]['fuel_litres'];assert a['objective']!=b['objective']
 z=e.execute('05',e.config('05'));assert z['total_minutes']>a['total_minutes']
def test_repeatability():
 d=e.config('11');assert e.execute('11',d)==e.execute('11',d)
def test_invalid():
 for key,value in [('blocked_arcs','S1>UNKNOWN'),('vehicle_available',1),('seed',-1)]:
  d=e.config('01');d[key]=value;assert c.post('/api/hybrid/8/01',json=d).status_code==422
 d=e.config('01');d['stops'][1]['id']=d['stops'][0]['id'];assert c.post('/api/hybrid/8/01',json=d).status_code==422
