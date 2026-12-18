import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_3 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/3/'+case).json()['inputs'];r=c.post('/api/hybrid/3/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200;r=r.json();assert 0<=r['score']<=100;assert len(r['model_evidence'])==4;assert abs(sum(x['strength'] for x in r['active_rules'])-1)<1e-9
 if case in ('09','10'):assert r['status']=='HOLD'
 if case in ('02','11'):assert r['priority']=='CRITICAL'
 if case=='07':assert any('address' in x for x in r['advice'])
 if case=='08':assert any('cancellation' in x for x in r['advice'])
 if case=='13':assert len(r['ranking'])==5;assert r['ranking'][-1]['status']=='HOLD'
def test_fuzzy():
 for x in [0,.1,.5,.9,1]:assert sum(e.memberships(x).values())==pytest.approx(1)
 a={'urgency':0,'late_risk':0,'importance':0,'value':0};assert e.fuzzy(a)[0]==0;assert e.fuzzy({k:1 for k in a})[0]==100
 a['urgency']=.9;assert e.fuzzy(a)[0]>0
 def score(u,l):return e.fuzzy(dict(urgency=u,late_risk=l,importance=0,value=0))[0]
 assert score(1,1)>score(1,0)+score(0,1)
def test_page():assert c.get('/ai/3').status_code==200;assert 'Reload Demo Data' in c.get('/ai/3').text
