import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_10 import engine as e
c=TestClient(app)
@pytest.mark.parametrize("case",[x[0] for x in e.CASES])
def test_scenario(case):
 d=c.get('/api/hybrid/10/'+case).json()['inputs']
 r=c.post('/api/hybrid/10/'+case,json=d)
 if case in ('14','15'): assert r.status_code==422;return
 assert r.status_code==200
 v=r.json()
 assert v['reference_matched'] and len(v['states'])==16
 assert sum(x['posterior'] for x in v['states'])==pytest.approx(1)
 assert 0<=v['posterior_multiple']<=v['posterior_any']<=1.0000000001
 if case=='12':assert v['status']=='SAFETY_HOLD'
 if case in ('01','13'):assert v['prior_any']==pytest.approx(v['posterior_any'])
def test_report():
 a=e.execute('01',e.config('01'));b=e.execute('02',e.config('02'));z=e.execute('03',e.config('03'))
 assert b['posterior_any']>a['posterior_any']>z['posterior_any']
def test_pages():
 assert 'Bayesian Reasoning' in c.get('/ai').text
 assert 'Execute Hybrid AI' in c.get('/ai/10').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/10/explain').text
 assert c.get('/health').json()['release']=='V49'
def test_unknown():
 assert c.get('/api/hybrid/10/unknown').status_code==404
def test_hand_calculation():
 r,z=e.infer([.5,0,0,0],'alert')
 assert z==pytest.approx(.3)
 assert sum(x['posterior'] for x in r if x['events'][0])==pytest.approx(11/12)
def test_combined():
 a=e.execute('01',e.config('01'));b=e.execute('11',e.config('11'))
 assert b['posterior_multiple']>a['posterior_multiple']
