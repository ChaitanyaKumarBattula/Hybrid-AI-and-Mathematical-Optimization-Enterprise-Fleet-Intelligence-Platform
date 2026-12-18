import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_5 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/5/'+case).json()['inputs'];r=c.post('/api/hybrid/5/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text
 v=r.json();assert v['reference_match']
 expected='INFEASIBLE' if case in ('09','10','13','14','15') else 'DEADLINE_MISSED' if case=='11' else 'DEADLINE_MET'
 assert v['status']==expected
 if expected=='INFEASIBLE':assert not v['steps'];return
 state=set(v['initial'])
 for s in v['steps']:
  assert set(s['pre'])<=state
  state=(state-set(s['delete']))|set(s['add'])
 assert 'delivered' in state
 names=[x['name'] for x in v['steps']]
 if case in ('06','08'):assert 'Travel via express' in names
 if case in ('01','07'):assert 'Travel via regular' in names
 if case=='02':assert 'Pack shipment' not in names
 if case=='03':assert 'Prepare documents' not in names
 if case=='04':assert 'Inspect vehicle' not in names
def test_page():
 assert '/ai/5/explain' in c.get('/ai/5').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/5/explain').text
 assert c.get('/api/hybrid/5/unknown').status_code==404
def test_cost_effects():
 b=e.execute('01',e.config('01'));q=e.execute('05',e.config('05'))
 assert q['total_minutes']>b['total_minutes']
 assert e.execute('02',e.config('02'))['total_minutes']==pytest.approx(b['total_minutes']-8)
