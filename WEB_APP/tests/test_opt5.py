import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_05 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/5/'+case).json()['inputs'];r=c.post('/api/optimisation/5/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a['certificate']
 if case in ('06','07','13'):assert a['status']=='INFEASIBLE' and a['reference_cost'] is None;return
 assert a['status']=='OPTIMAL_REVIEW' and a['total_cost']==pytest.approx(a['reference_cost'])
 assert sorted(j for x in a['allocation'] for j in x['shifts'])==list(range(1,len(d['shifts'])+1))
def test_normal():assert e.execute('01')['total_cost']==1064

def test_absence():assert not e.execute('02')['allocation'][1]['shifts']
def test_boundary():
 a=e.execute('14');assert a['certificate'];assert a['total_cost']==1064

def test_pages():
 for p in ['/optimisation','/optimisation/5','/optimisation/5/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/5"' in c.get('/optimisation').text
 assert c.get('/health').json()['optimisation_algorithms']==10
 assert c.get('/api/optimisation/5/unknown').status_code==404

def test_invalid():assert c.post('/api/optimisation/5/01',json={}).status_code==422
