import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from AI_MODELS import engine as e
c=TestClient(app)
def defaults(n):return {f['name']:f['default'] for f in e.schema(n)}
def test_home():
 r=c.get('/');assert r.status_code==200 and r.text.count('enterprise-tile')==9 and r.text.count('disabled')==0
 assert c.get('/engineering').status_code==200
 assert c.get('/ai').text.count('data-ai=')==12
 assert c.get('/health').json()['ai_algorithms']==12
def test_ml_sort():
 import re
 titles=re.findall(r'<strong>(.*?)</strong>',c.get('/ml').text)[:22];assert titles==sorted(titles,key=str.casefold)
@pytest.mark.parametrize('n',range(1,13))
def test_ai(n):
 id=f'AI{n:02}';assert c.get('/api/ai/'+id).status_code==200
 r=c.post('/api/ai/'+id+'/execute',json=defaults(n));assert r.status_code==200,r.text
 assert r.json()['result']==e.run(n,defaults(n))
 assert c.post('/api/ai/'+id+'/execute',json={}).status_code==422
@pytest.mark.parametrize('closed',['None']+[a+'-'+b for a,b,_ in e.EDGES])
def test_search(closed):
 for a in e.NODES:
  for b in e.NODES:
   d=dict(origin=a,destination=b,closed_road=closed);assert e.run(1,d)['cost']==e.run(2,d)['cost']
   # Independent BFS distance oracle
   g=e.graph(closed);dist={a:0};q=[a]
   for x in q:
    for y in g[x]:
     if y not in dist:dist[y]=dist[x]+1;q.append(y)
   assert e.run(3,d)['hops']==dist.get(b)
def test_constraints():
 assert e.run(6,dict(jobs=4,heavy_jobs=3))['status']=='INFEASIBLE'
 assert e.run(4,dict(battery_percent=100,engine_temp_c=80,brake_fault='Yes'))['decision']=='HOLD'
 assert e.run(7,dict(vehicle_ready='Yes',cargo_loaded='Yes'))['plan']==['Dispatch','Deliver']
@pytest.mark.parametrize('n',[9,10,11])
def test_objectives(n):
 r=e.run(n,defaults(n));v=r.get('objective',r.get('weighted_tardiness'));assert v>=r['exact_reference']-1e-9 and all(a>=b for a,b in zip(r['best_history'],r['best_history'][1:]))
