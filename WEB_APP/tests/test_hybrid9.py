
import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_9 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_scenario(case):
 d=c.get('/api/hybrid/9/'+case).json()['inputs'];res=c.post('/api/hybrid/9/'+case,json=d)
 if case=='11':assert res.status_code==422;return
 assert res.status_code==200;v=res.json()
 expected=0 if case in ('08','13','15') else 5 if case in ('09','10') else 1 if case=='12' else 6
 assert len(v['contracts'])==expected
 assert v['reference_invariants_passed']
 assert v['fuel_litres']==pytest.approx(sum(x['fuel_litres'] for x in v['contracts']))
 assert [x['sequence'] for x in v['events']]==list(range(1,len(v['events'])+1))
 for a in v['contracts']:
  j=next(j for j in d['jobs'] if j['id']==a['job'])
  assert a['end']==pytest.approx(a['start']+a['loading_minutes']+a['travel_minutes']+j['service_minutes'])
  assert a['score']==pytest.approx(d['fuel_weight']*a['fuel_litres']+d['time_weight']*a['end'])
 if case in ('03','15'):
  assert any(x['performative']=='WITHDRAW' for x in v['events'])
  assert all(x['vehicle']!='V1' for x in v['contracts'])
  assert sum(x['performative']=='CANCEL' for x in v['events'])==len(v['initial_contracts'])
 if case in ('05','06'):assert all(x['vehicle']!='V1' for x in v['contracts'])
def test_pages():
 s=c.get('/ai/9').text
 assert 'Execute Hybrid AI' in s and 'Reload Demo Data' in s and '/ai/9/explain' in s
 assert 'Typical Inputs to the AI Algorithm' in c.get('/ai/9/explain').text
 assert 'Multi-Agent System' in c.get('/ai').text
 assert c.get('/health').json()['release']=='V49'
def test_invalid():
 d=e.config('01');d['bays']=-1
 assert c.post('/api/hybrid/9/01',json=d).status_code==422
 assert c.get('/api/hybrid/9/unknown').status_code==404
def test_priority():
 a=e.execute('01',e.config('01'));b=e.execute('02',e.config('02'))
 assert a['contracts'][0]['job']!=b['contracts'][0]['job']
 assert b['contracts'][0]['job']=='J6'
def test_models():
 a=e.execute('01',e.config('01'));b=e.execute('04',e.config('04'));z=e.execute('05',e.config('05'))
 assert b['contracts'][0]['loading_minutes']>a['contracts'][0]['loading_minutes']
 assert z['risks']['V1']['risk_flag']
 assert a['risks']['V1']['risk_flag']==False
def test_bid_winner():
 a=e.execute('01',e.config('01'))
 for contract in a['contracts']:
  bids=[x['bid'] for x in a['events'] if x['performative']=='PROPOSE' and x['job']==contract['job']]
  assert contract==min(bids,key=lambda x:(x['score'],x['vehicle']))
