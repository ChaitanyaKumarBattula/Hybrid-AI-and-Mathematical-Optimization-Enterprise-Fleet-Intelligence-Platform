from WEB_APP.tests.test_operations import c,setup,add
import pytest
@pytest.mark.parametrize('url',['/command-centre','/analytics-centre','/engineering'])
def test_pages(c,url):assert c.get(url).status_code==200 and url in c.get('/').text

def test_empty(c):
 d=c.get('/api/centres/summary').json();assert d['counts']['shipments']==0 and d['delivery_share'] is None and d['recommendations']==[]
def test_recommendation(c):
 a,b,d,v,s,i=setup(c);r=c.get('/api/centres/summary').json();assert r['recommendations'][0]['vehicle']=='KA01' and r['fleet']['Ready']==1;assert c.get('/api/operations/shipments').json()[0]['status']=='Registered'
def test_no_double_recommendation(c):
 a,b,d,v,s,i=setup(c);add(c,'shipments',s);r=c.get('/api/centres/summary').json();assert sum(x['vehicle'] is not None for x in r['recommendations'])==1

def test_lifecycle(c):
 a,b,d,v,s,i=setup(c);u=f'/api/operations/shipments/{i}';s.update(vehicle_id=v,status='Assigned');assert c.put(u,json=s).status_code==200;assert c.get('/api/centres/summary').json()['fleet']['Ready']==0
 s['status']='In transit';assert c.put(u,json=s).status_code==200;s['status']='Delivered';assert c.put(u,json=s).status_code==200;r=c.get('/api/centres/summary').json();assert r['delivery_share']==100 and r['fleet']['Ready']==1

def test_advisory(c):
 *_,i=setup(c);r=c.post('/api/centres/advisory',json=dict(shipment_id=i,distance_km=30,traffic_index=.3,vehicle_type='light_truck',load_fraction=.8));assert r.status_code==200,r.text;assert r.json()['ML01']['travel_minutes']>0 and r.json()['ML04']['fuel_litres']>=0

def test_advisory_missing(c):assert c.post('/api/centres/advisory',json={}).status_code==422

def test_engineering(c):
 r=c.get('/api/centres/engineering').json();assert len(r['models'])==22 and all(x['status']=='Checksum verified' for x in r['models']);assert r['ai_workbenches']==12 and r['optimisation_workbenches']==10
