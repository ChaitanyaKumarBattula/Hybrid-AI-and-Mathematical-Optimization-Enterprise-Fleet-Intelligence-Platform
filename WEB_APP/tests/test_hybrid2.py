import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_2 import engine as e
from AI_MODELS.AI_1 import engine as a
c=TestClient(app)
EXPECTED={'01':'GREEN','02':'BLUE','03':'BLUE','04':'AMBER','05':'AMBER','06':'AMBER','07':'AMBER','08':'BLUE','09':'AMBER','10':'RED','11':'RED','13':'AMBER'}
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_cases(case):
 d=c.get('/api/hybrid/2/'+case);assert d.status_code==200
 r=c.post('/api/hybrid/2/'+case,json=d.json()['inputs'])
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text
 v=r.json();assert v['decision']==EXPECTED[case];assert len(v['model_evidence'])==5
 assert len(v['rules'])==11
 if case=='13':assert not v['model_evidence']['ML16']['output']['anomaly_flag'] and any(x['id']=='R11' and x['triggered'] for x in v['rules'])
 if case=='10':assert any(x['id']=='R02' and x['triggered'] for x in v['rules'])
 if case=='11':assert any(x['id']=='R01' and x['triggered'] for x in v['rules'])
def test_invalid():
 assert c.post('/api/hybrid/2/01',json={}).status_code==422
 assert c.get('/api/hybrid/2/99').status_code==404
 assert c.post('/api/hybrid/2/01',json=dict(e.DEFAULT,age_years=99)).status_code==422
 assert c.get('/ai/2').status_code==200
 def fail(*args):raise RuntimeError('test failure')
 from unittest.mock import patch
 with patch.object(e.ml,'run',fail):
  with pytest.raises(RuntimeError):e.execute('01',e.DEFAULT)
def test_ai1_override():
 d=a.config('07');r=a.execute('07',d);s=a.execute('07',dict(d,bridge_weight_limit=20));assert r['path']!=s['path'] and s['reference_match'];assert s['bridge_weight_limit_override']==20
 assert c.get('/api/hybrid/1/07').json()['road_constraints']['bridge_editable']
 assert c.post('/api/hybrid/1/07',json=dict(d,bridge_weight_limit=0)).status_code==422
