import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_03 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/3/'+case).json()['inputs'];r=c.post('/api/optimisation/3/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json()
 if case in ('03','06','07','08'):assert a['status']=='INFEASIBLE' and a['enumeration_cost'] is None;return
 assert a['status']=='OPTIMAL_REVIEW' and a['certificate'] and a['mip_gap']<1e-7
 assert a['enumeration_cost']==pytest.approx(a['total_cost'])
 assert sorted(i for route in a['allocation'] for i in route['route'][1:-1])==list(range(1,len(d['customers'])+1))
def test_normal():
 a=e.execute('01',e.config('01'));assert a['total_cost']==pytest.approx(2238.764254249264);assert len(a['allocation'])==2
 def check(r):return r['route'][0]==r['route'][-1]==0
 assert all(check(r) for r in a['allocation'])
def test_closure():assert all((0,1) not in list(zip(r['route'],r['route'][1:])) for r in e.execute('04',e.config('04'))['allocation'])
def test_extra_vehicle():assert e.execute('12',e.config('12'))['total_cost']<e.execute('01',e.config('01'))['total_cost']
def test_pages():
 for p in ['/optimisation','/optimisation/3','/optimisation/3/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/3"' in c.get('/optimisation').text
 assert c.get('/api/optimisation/3/unknown').status_code==404
 assert c.get('/health').json()['optimisation_algorithms']==10
def test_invalid():assert c.post('/api/optimisation/3/01',json={}).status_code==422
