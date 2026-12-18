import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_04 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case,title',e.CASES)
def test_cases(case,title):
 d=c.get('/api/optimisation/4/'+case).json()['inputs'];r=c.post('/api/optimisation/4/'+case,json=d)
 if case=='13':assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json()
 if case in ('04','06','07','08'):assert a['status']=='INFEASIBLE' and a['enumeration_cost'] is None;return
 assert a['status']=='OPTIMAL_REVIEW' and a['certificate'] and a['mip_gap']<1e-7
 assert a['enumeration_cost']==pytest.approx(a['total_cost'])
 for tour in a['allocation']:
  for stop in tour['schedule']:
   assert stop['earliest']<=stop['service_start']<=stop['latest']+1e-8
   assert stop['waiting']>=0
   assert stop['departure']>=stop['service_start']
 assert sorted(i for route in a['allocation'] for i in route['route'][1:-1])==list(range(1,len(d['customers'])+1))
def test_normal():
 a=e.execute('01',e.config('01'));assert a['total_cost']==pytest.approx(2238.764254249264);assert len(a['allocation'])==2
 def check(r):return r['route'][0]==r['route'][-1]==0
 assert all(check(r) for r in a['allocation'])
def test_reverse():
 a=e.execute('03',e.config('03'));assert any(r['route']==[0,2,1,0] for r in a['allocation'])
def test_wait_and_boundary():
 a=e.execute('14',e.config('14'));s=next(s for r in a['allocation'] for s in r['schedule'] if s['customer']==1);assert s['service_start']==100 and s['waiting']>0
def test_pages():
 for p in ['/optimisation','/optimisation/4','/optimisation/4/explain']:assert c.get(p).status_code==200
 assert 'href="/optimisation/4"' in c.get('/optimisation').text
 assert c.get('/api/optimisation/4/unknown').status_code==404
 assert c.get('/health').json()['optimisation_algorithms']==10
def test_invalid():assert c.post('/api/optimisation/4/01',json={}).status_code==422
