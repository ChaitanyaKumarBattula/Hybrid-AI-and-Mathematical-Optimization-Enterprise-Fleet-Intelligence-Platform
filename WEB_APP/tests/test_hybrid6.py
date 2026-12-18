import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_6 import engine as e
c=TestClient(app)
EXPECTED={'01':'NOTIFY_AND_MONITOR','02':'REQUEST_ALTERNATE_ROUTE','03':'ESCALATE','04':'REQUEST_ALTERNATE_ROUTE','05':'ARRANGE_INSPECTION','06':'REQUEST_SPARE_TRANSFER','07':'ESCALATE','08':'RESCHEDULE_LOADING','09':'REQUEST_EXTRA_STAFF','10':'ESCALATE','11':'ESCALATE','13':'SAFETY_HOLD','14':'ESCALATE','15':'ESCALATE','16':'NOTIFY_AND_MONITOR','17':'REQUEST_ALTERNATE_ROUTE','18':'ARRANGE_INSPECTION','19':'REQUEST_SPARE_TRANSFER'}
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/6/'+case).json()['inputs'];r=c.post('/api/hybrid/6/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text
 v=r.json();assert v['reference_match'];assert v['recommendation']==EXPECTED[case];assert v['library_size']==72
 if v['status']=='RECOMMEND_REVIEW':
  assert v['selected_case']['compatible'];assert v['selected_case']['similarity']>=e.THRESHOLD
  assert e.feasible(v['recommendation'],d)
 else:assert v['selected_case'] is None
 if case=='15':assert v['best_compatible']['similarity']<e.THRESHOLD
 if case in ('11','14'):assert v['eligible_count']==0

def test_pages():
 assert '/ai/6/explain' in c.get('/ai/6').text
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/6/explain').text
 assert c.get('/api/hybrid/6/unknown').status_code==404
 assert 'Case-Based Reasoning' in c.get('/ai').text
 assert c.get('/health').json()['release']=='V49'

def test_ml_features():
 a=e.execute('01',e.config('01'));b=e.execute('02',e.config('02'));h=e.execute('06',e.config('06'))
 assert b['query_vector']['deadline_pressure']>a['query_vector']['deadline_pressure']
 assert h['query_vector']['breakdown_probability']>a['query_vector']['breakdown_probability']
 assert sum(a['weights'].values())==pytest.approx(1)

def test_validation():
 d=e.config('01');d['reported_stop']=1
 assert c.post('/api/hybrid/6/01',json=d).status_code==422

def test_history_integrity():
 rows=e.history();assert len({r['id'] for r in rows})==72
 assert all(e.vector(r['observations'],r['model_evidence'])==pytest.approx(r['vector']) for r in rows)
 assert all(r['observations']!=e.config(c) for r in rows for c,_,_ in e.CASES)

def test_controlled_ml_effect():
 a,b=[e.execute(c,e.config(c)) for c in ('16','17')];x,y=[e.execute(c,e.config(c)) for c in ('18','19')]
 assert a['query_vector']['severity']==b['query_vector']['severity'] and a['query_vector']['elapsed_delay']==b['query_vector']['elapsed_delay']
 assert a['query_vector']['breakdown_probability']==b['query_vector']['breakdown_probability']
 assert a['recommendation']!=b['recommendation']
 assert x['query_vector']['severity']==y['query_vector']['severity'] and x['query_vector']['elapsed_delay']==y['query_vector']['elapsed_delay']
 assert x['query_vector']['deadline_pressure']==pytest.approx(y['query_vector']['deadline_pressure'])
 assert x['recommendation']!=y['recommendation']
