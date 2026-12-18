import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
@pytest.fixture
def c(tmp_path,monkeypatch):
 monkeypatch.setenv('FLEET_OPERATIONS_DB',str(tmp_path/'ops.db'));return TestClient(app)
def add(c,t,d):
 r=c.post('/api/operations/'+t,json=d);assert r.status_code==201,r.text;return r.json()['id']
def setup(c):
 a=add(c,'customers',{'name':'Acme','location':'Mysuru'});b=add(c,'warehouses',{'name':'Depot','location':'Bengaluru'});d=add(c,'drivers',{'name':'Driver','license':'DL1'});v=add(c,'vehicles',{'registration':'KA01','capacity':5,'driver_id':d,'status':'Available'});s={'customer_id':a,'warehouse_id':b,'weight':4,'destination':'Mysuru','vehicle_id':None,'status':'Registered'};i=add(c,'shipments',s);return a,b,d,v,s,i
@pytest.mark.parametrize('url',['/master-data','/shipment-management','/fleet-management'])
def test_pages(c,url):assert c.get(url).status_code==200 and url in c.get('/').text
def test_workflow(c):
 a,b,d,v,s,i=setup(c);u=f'/api/operations/shipments/{i}';s.update(vehicle_id=v,status='Assigned');assert c.put(u,json=s).status_code==200;s['status']='In transit';assert c.put(u,json=s).status_code==200;s['status']='Delivered';assert c.put(u,json=s).status_code==200;assert c.get('/api/operations/shipments').json()[0]['status']=='Delivered'
def test_capacity(c):
 *_,v,s,i=setup(c);s.update(vehicle_id=v,status='Assigned',weight=6);assert c.put(f'/api/operations/shipments/{i}',json=s).status_code==409
def test_linked_delete(c):
 a,*_=setup(c);assert c.delete(f'/api/operations/customers/{a}').status_code==409
def test_validation(c):assert c.post('/api/operations/vehicles',json={'registration':'X','capacity':0,'driver_id':None,'status':'Available'}).status_code==422
def test_duplicate(c):
 add(c,'drivers',{'name':'A','license':'L'});assert c.post('/api/operations/drivers',json={'name':'B','license':'L'}).status_code==409
def test_active(c):
 a,b,d,v,s,i=setup(c);s.update(vehicle_id=v,status='Assigned');assert c.put(f'/api/operations/shipments/{i}',json=s).status_code==200;assert c.put(f'/api/operations/vehicles/{v}',json={'registration':'KA01','capacity':5,'driver_id':d,'status':'Maintenance'}).status_code==409
 i2=add(c,'shipments',dict(s,status='Registered',vehicle_id=None));assert c.put(f'/api/operations/shipments/{i2}',json=s).status_code==409
def test_crud(c):
 i=add(c,'customers',{'name':'A','location':'B'});assert c.put(f'/api/operations/customers/{i}',json={'name':'C','location':'D'}).status_code==200;assert c.get('/api/operations/customers').json()[0]['name']=='C';assert c.delete(f'/api/operations/customers/{i}').status_code==200;assert c.get('/api/operations/customers').json()==[]
