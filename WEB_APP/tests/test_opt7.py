import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_07 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/7/'+case).json()['inputs'];r=c.post('/api/optimisation/7/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a['certificate']
 if case=='05':assert a['status']=='INFEASIBLE';return
 assert a['status']=='OPTIMAL_REVIEW' and a['total_value']==pytest.approx(a['reference_value'])
 assert a['weight_used']<=d['weight_capacity']+1e-7 and a['volume_used']<=d['volume_capacity']+1e-7
 assert all(not x['mandatory'] or x['selected'] for x in a['allocation'])
def test_greedy():assert e.execute('12')['total_value']==20
def test_mandatory():assert next(x for x in e.execute('04')['allocation'] if x['id']=='J1')['selected']
def test_unavailable():
 d=e.config('01');d['items'][0].update(mandatory=True,available=False);assert e.execute('01',d)['status']=='INFEASIBLE'
def test_pages():
 for p in ['/optimisation','/optimisation/7','/optimisation/7/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/7"' in c.get('/optimisation').text
 assert c.get('/health').json()['optimisation_algorithms']==10
 assert c.get('/api/optimisation/7/unknown').status_code==404
def test_invalid():assert c.post('/api/optimisation/7/01',json={}).status_code==422
