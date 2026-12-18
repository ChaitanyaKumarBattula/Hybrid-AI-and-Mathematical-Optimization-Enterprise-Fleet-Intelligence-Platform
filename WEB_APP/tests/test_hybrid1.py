import pytest,math
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS.AI_1 import engine as e
c=TestClient(app)
@pytest.mark.parametrize('case',[x[0] for x in e.CASES])
def test_case(case):
 d=c.get('/api/hybrid/1/'+case).json()['inputs'];r=c.post('/api/hybrid/1/'+case,json=d)
 if case=='12':assert r.status_code==422;return
 assert r.status_code==200,r.text;v=r.json();assert v['reference_match'];assert all(not x['closed'] and x['weight_limit']>=d['vehicle_weight'] for x in v['selected_edges']);assert all(x['minutes']>0 and x['fuel_litres']>=0 for x in v['selected_edges'])
 if case=='10':assert v['status']=='UNREACHABLE' and v['travel_minutes'] is None
 elif case=='11':assert v['travel_minutes']==v['fuel_litres']==0
 else:assert v['path'][0]==v['origin'] and v['path'][-1]==v['destination'];assert math.isclose(sum(x['minutes'] for x in v['selected_edges']),v['travel_minutes'])
 if case=='05':assert v['network_nodes']==1000
 if case=='08':assert v['network_nodes']==10000
 if case=='07':assert v['excluded_edges']>0
 if case=='09':assert v['excluded_edges']>0

def test_routes():
 assert c.get('/ai/1').status_code==200
 assert c.get('/api/hybrid/1/99').status_code==404
 assert c.post('/api/hybrid/1/99',json=e.DEFAULT).status_code==422
 assert c.post('/api/hybrid/1/01',json={}).status_code==422
 assert c.get('/api/hybrid/1/catalogue/download').status_code==200

def test_traffic_change():
 a=e.execute('01',e.config('01'));b=e.execute('06',e.config('06'));assert a['path']!=b['path'];assert b['travel_minutes']>a['travel_minutes']
