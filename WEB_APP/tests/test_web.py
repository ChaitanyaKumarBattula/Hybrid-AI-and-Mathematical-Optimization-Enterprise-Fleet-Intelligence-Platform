import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from WEB_APP import models as m
client=TestClient(app)
def test_home():
 r=client.get('/ml');assert r.status_code==200 and r.text.count('data-model=')==22 and 'FLEET INTELLIGENCE' in r.text
 assert client.get('/health').json()['models']==22
@pytest.mark.parametrize('n',range(1,23))
def test_inference(n):
 id=m.mid(n);r=client.get('/api/models/'+id);assert r.status_code==200,r.text
 d=m.defaults(n);d={'routes':[d,d]} if n==19 else d
 r=client.post('/api/models/'+id+'/predict',json=d);assert r.status_code==200,r.text
 assert r.json()['source']=='supplied' and r.json()['result']
 assert client.get('/api/models/'+id+'/notebook').status_code==200
 assert client.get('/api/models/'+id+'/report').status_code==200
@pytest.mark.parametrize('n',range(1,23))
def test_invalid(n):assert client.post('/api/models/'+m.mid(n)+'/predict',json={}).status_code==422
def test_missing():assert client.get('/api/models/ML99').status_code==404
