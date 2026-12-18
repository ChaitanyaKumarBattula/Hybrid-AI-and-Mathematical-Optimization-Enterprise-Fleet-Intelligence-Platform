import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_08 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/8/'+case).json()['inputs'];r=c.post('/api/optimisation/8/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a['certificate']
 if case in ('04','07','09'):assert a['status']=='INFEASIBLE';return
 assert a['status']=='OPTIMAL_REVIEW' and a['total_cost']==pytest.approx(a['reference_cost'])
 assert sorted(j for x in a['allocation'] for j in x['customers'])==sorted(x['id'] for x in d['customers'])
 assert all(x['load']<=x['capacity']+1e-7 and (not x['customers'] or x['opened']) for x in a['allocation'])
def test_normal():
 a=e.execute('01');assert a['total_cost']==346 and a['opened_count']==2
 assert a['allocation'][0]['customers']==['C1','C2']
def test_closed():assert e.execute('03')['total_cost']==466
def test_mandatory_empty():
 d=e.config('10');d['facilities'][0]['mandatory']=True;assert e.execute('10',d)['total_cost']==100
def test_pages():
 for p in ['/optimisation','/optimisation/8','/optimisation/8/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/8"' in c.get('/optimisation').text
 assert c.get('/health').json()['optimisation_algorithms']==10
 assert c.get('/api/optimisation/8/unknown').status_code==404
def test_invalid():assert c.post('/api/optimisation/8/01',json={}).status_code==422
