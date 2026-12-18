import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_02 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/2/'+case).json()['inputs'];r=c.post('/api/optimisation/2/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json()
 if case in ('04','05','06','09','12'):assert a['status']=='INFEASIBLE';return
 assert a['status']=='OPTIMAL_REVIEW' and a['certificate'] and a['mip_gap']<1e-7
 assert a['enumeration_cost']==pytest.approx(a['total_cost'])
def test_normal():
 r=e.execute('01',e.config('01'));assert r['total_cost']==pytest.approx(11048.680057156245) and r['total_trips']==3
 defunct=[a for a in r['allocation'] if not a['active']];assert all(a['trips']==0 for a in defunct)
def test_zero():assert e.execute('07',e.config('07'))['vehicles_activated']==0
def test_fuel():assert e.execute('08',e.config('08'))['total_cost']>e.execute('01',e.config('01'))['total_cost']
def test_pages():
 for p in ['/optimisation','/optimisation/2','/optimisation/2/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/2"' in c.get('/optimisation').text
 assert c.get('/api/optimisation/2/unknown').status_code==404
 assert c.get('/health').json()['optimisation_algorithms']==10
def test_invalid():assert c.post('/api/optimisation/2/01',json={}).status_code==422
