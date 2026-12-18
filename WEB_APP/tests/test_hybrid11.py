import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_11 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/11/'+case).json()['inputs'];r=c.post('/api/hybrid/11/'+case,json=d)
 if case=='11':assert r.status_code==422;return
 assert r.status_code==200;v=r.json();assert sum(x['visits'] for x in v['actions'])==d['iterations'];assert 0<=v['dispatch_now']<=min(d['backlog']+d['urgent_backlog'],d['vehicles'].count(0));assert v['regret']>=0
 assert v['urgent_now']==min(d['urgent_backlog'],v['dispatch_now'])
 if case in ('07','08'):assert v['dispatch_now']==0
 if case=='04':assert v['dispatch_now']==1 and v['idle_reserved']==2 and v['regret']==pytest.approx(0)
 if case=='06':assert v['urgent_now']==3
 if case=='05':assert v['dispatch_now']==0
 if case=='01':assert v['dispatch_now']==3 and v['regret']==pytest.approx(0)
def test_pages():
 assert 'Monte Carlo Tree Search' in c.get('/ai').text
 assert 'Execute Hybrid AI' in c.get('/ai/11').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/11/explain').text
 assert c.get('/health').json()['release']=='V49'
def test_unknown():assert c.get('/api/hybrid/11/unknown').status_code==404
def test_hand_calculation():
 d=e.config('01');d.update(horizon=1,backlog=1,urgent_backlog=1,vehicles=[0],iterations=100,waiting_cost=8,urgent_waiting_cost=50,terminal_cost=25,urgent_terminal_cost=120,fuel_weight=1)
 v=e.solve(d,2,10);assert v['exact_optimal_cost']==43;assert v['actions'][0]['exact_cost']==203;assert v['dispatch_now']==1
def test_reproducible():
 d=e.config('04');assert e.solve(d,2,8.88)==e.solve(d,2,8.88)
def test_invalid_shared():
 d=e.config('01');d['fuel']['distance_km']+=1
 with pytest.raises(ValueError):e.validate(d)
