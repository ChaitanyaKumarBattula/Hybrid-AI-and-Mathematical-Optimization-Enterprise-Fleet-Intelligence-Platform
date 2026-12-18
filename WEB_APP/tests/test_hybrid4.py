import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_4 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/4/'+case).json()['inputs'];r=c.post('/api/hybrid/4/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text;r=r.json();a=r['assignments'];assert r['reference_match'];assert len(a)==len({x['vehicle'] for x in a})==len({x['driver'] for x in a});assert all(x in r['domains'][x['job']] for x in a)
 expected={'06':2,'10':1,'11':0,'13':4}.get(case,3);assert len(a)==expected
 if case in ('04','08','09'):assert all(x['vehicle']!='V3' for x in a)
 if case=='09':assert next(x for x in r['model_evidence']['ML05'] if x['vehicle']=='V3')['output']['risk_flag']
@pytest.mark.parametrize('n',range(1,5))
def test_explanation(n):
 page=c.get(f'/ai/{n}');assert page.status_code==200 and f'/ai/{n}/explain' in page.text and 'Reload Demo Data' in page.text
 r=c.get(f'/ai/{n}/explain');assert r.status_code==200 and 'Typical Inputs to the AI Algorithm' in r.text and f'/ai/{n}' in r.text
 defunct=c.get('/ai/13/explain');assert defunct.status_code==404
