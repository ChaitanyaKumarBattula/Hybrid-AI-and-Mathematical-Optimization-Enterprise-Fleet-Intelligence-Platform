import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_06 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/6/'+case).json()['inputs'];r=c.post('/api/optimisation/6/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a['certificate']
 if case in ('03','05','09'):assert a['status']=='INFEASIBLE' and a['reference_cost'] is None;return
 assert a['status']=='OPTIMAL_REVIEW' and a['total_cost']==pytest.approx(a['reference_cost'])
 assert a['delivered_tonnes']==sum(d['demand'].values())
 assert all(0<=x['tonnes']<=x['capacity'] for x in a['allocation'])
def test_normal():assert e.execute('01')['total_cost']==585
def test_closure():assert e.execute('04')['total_cost']==722
def test_reverse():
 r=e.execute('12');assert r['total_cost']==4 and r['reverse_arc_uses']>=1
def test_pages():
 for p in ['/optimisation','/optimisation/6','/optimisation/6/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/6"' in c.get('/optimisation').text
 assert c.get('/health').json()['optimisation_algorithms']==10
 assert c.get('/api/optimisation/6/unknown').status_code==404
def test_invalid():assert c.post('/api/optimisation/6/01',json={}).status_code==422
