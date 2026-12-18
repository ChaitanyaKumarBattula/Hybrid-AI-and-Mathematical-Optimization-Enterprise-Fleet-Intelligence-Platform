import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_09 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/9/'+case).json()['inputs'];r=c.post('/api/optimisation/9/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a['certificate']
 if case in ('07','10'):assert a['status']=='INFEASIBLE';return
 assert a['status']=='PARETO_REVIEW' and a['reference_count']==len(a['frontier'])
 for x in a['frontier']:
  assert len(x['allocation'])==len(d['shipments'])
  for k in ('cost','minutes','carbon'):assert x[k]==pytest.approx(sum(y[k] for y in x['allocation']),abs=1e-6)
  assert d['time_limit'] is None or x['minutes']<=d['time_limit']
  assert d['carbon_limit'] is None or x['carbon']<=d['carbon_limit']
def test_tradeoff():
 f=e.execute('01')['frontier'];assert len(f)>1 and min(x['minutes'] for x in f)<f[0]['minutes']
def test_empty():assert e.execute('09')['frontier'][0]['cost']==0
def test_unavailable():assert all(x['alternative']!='express' for p in e.execute('04')['frontier'] for x in p['allocation'])
def test_invalid():assert c.post('/api/optimisation/9/01',json={}).status_code==422
def test_pages():
 for p in ['/optimisation','/optimisation/9','/optimisation/9/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/9"' in c.get('/optimisation').text
 assert c.get('/health').json()['optimisation_algorithms']==10
 assert c.get('/api/optimisation/9/unknown').status_code==404
