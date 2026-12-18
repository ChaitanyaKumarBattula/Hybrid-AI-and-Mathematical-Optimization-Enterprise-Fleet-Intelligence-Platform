import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_01 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/1/'+case).json()['inputs'];r=c.post('/api/optimisation/1/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json()
 if case in ('03','05','09'):assert a['status']=='INFEASIBLE';return
 assert a['status']=='OPTIMAL_REVIEW' and a['certificate'] and abs(a['duality_gap'])<1e-6
 if case!='12':assert a['enumeration_cost']==pytest.approx(a['total_cost'])
def test_normal():
 r=e.execute('01',e.config('01'));assert r['total_cost']==2300 and r['allocation']==[[4,4,0],[0,1,6]]
def test_closure():assert e.execute('04',e.config('04'))['total_cost']==2970
def test_fuel():assert e.execute('15',e.config('15'))['total_cost']>e.execute('14',e.config('14'))['total_cost']
def test_pages():
 for p in ['/optimisation','/optimisation/1','/optimisation/1/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation"' in c.get('/').text
 assert c.get('/api/optimisation/1/unknown').status_code==404
def test_invalid_shape():assert c.post('/api/optimisation/1/01',json={}).status_code==422
