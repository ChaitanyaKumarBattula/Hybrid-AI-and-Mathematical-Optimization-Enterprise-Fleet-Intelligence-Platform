import re
from fastapi.testclient import TestClient
from WEB_APP.main import app
c=TestClient(app)
def test_home():
 s=c.get('/').text
 assert 'Operational Modules' not in s
 for p in ['/master-data','/shipment-management','/fleet-management','/ml','/ai','/optimisation','/command-centre','/analytics-centre','/engineering']:
  assert f'href="{p}"' in s and c.get(p).status_code==200

def test_clean_workbenches():
 for p,n in [('ai',12),('optimisation',10)]:
  s=c.get('/'+p).text
  assert not re.search(r'\b(?:AI|OPT)_\d+\b',s)
  for i in range(1,n+1):
   for tail in ['', '/explain']:
    r=c.get(f'/{p}/{i}{tail}');assert r.status_code==200
    assert not re.search(r'\b(?:AI|OPT)_\d+\b',r.text), (p,i,tail)
   if p=='optimisation':assert 'id="inputs"' in c.get(f'/{p}/{i}').text
