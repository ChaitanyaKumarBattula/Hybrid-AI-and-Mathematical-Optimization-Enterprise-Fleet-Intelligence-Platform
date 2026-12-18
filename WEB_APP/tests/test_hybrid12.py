import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_12 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/12/'+case).json()['inputs'];r=c.post('/api/hybrid/12/'+case,json=d)
 if case=='11':assert r.status_code==422;return
 assert r.status_code==200,r.text;v=r.json();assert v['reference_match'];assert v['worst_loss']==pytest.approx(min(x['worst_loss'] for x in v['strategies']));assert v['search']['leaves']<=v['exhaustive_leaves']
 if case=='12':assert v['strategy']=='hold' and v['status']=='SAFETY_HOLD'
 if case=='02':assert v['strategy']=='prebook_diversion'
 if case=='03':assert v['strategy']=='reserve_spare'
 if case=='13':assert v['strategy']=='standard'
def test_pages():
 assert 'Minimax / Alpha-Beta Pruning' in c.get('/ai').text
 assert 'Execute Hybrid AI' in c.get('/ai/12').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/12/explain').text
 assert c.get('/health').json()['release']=='V49'
def test_unknown():assert c.get('/api/hybrid/12/unknown').status_code==404
def test_hand_calculation():
 d=e.config('13');d.update(fuel_weight=2,time_weight=1,late_weight=3,risk_weight=30,deadline=10)
 v=e.solve(d,20,5,.1);assert v['worst_loss']==pytest.approx(63);assert v['strategy']=='standard'
def test_invalid_shared():
 d=e.config('01');d['health']['age_years']=8
 with pytest.raises(ValueError):e.validate(d)
def test_safety_override():
 d=e.config('12');d['hold_loss']=5000;assert e.solve(d,20,5,.1)['strategy']=='hold'
