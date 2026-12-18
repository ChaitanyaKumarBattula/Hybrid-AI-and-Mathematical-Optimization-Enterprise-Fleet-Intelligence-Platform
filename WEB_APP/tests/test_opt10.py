import pytest
from fastapi.testclient import TestClient
from WEB_APP.main import app
from OPT_MODELS.OPT_10 import engine as e
c=TestClient(app)
@pytest.mark.parametrize("case,title",e.CASES)
def test_cases(case,title):
 d=c.get("/api/optimisation/10/"+case).json()["inputs"]
 r=c.post("/api/optimisation/10/"+case,json=d)
 if case=="13":assert r.status_code==422;return
 assert r.status_code==200,r.text
 a=r.json();assert a["certificate"]
 if case=="12":assert a["status"]=="INFEASIBLE";return
 assert a["status"]=="OPTIMAL_REVIEW"
 assert a["total_cost"]==pytest.approx(a["reservation_cost"]+sum(x["probability"]*x["recourse_cost"] for x in a["allocation"]))
 for x in a["allocation"]:
  assert x["owned"]<=a["reserve"] and x["outsourced"]<=d["outsource_limit"]
  assert (x["owned"]+x["outsourced"])*d["truck_capacity"]+x["shortage"]>=x["demand"]
  if d["hard_service"]:assert x["shortage"]==0
def test_normal():assert e.execute("01")["total_cost"]==1015
def test_low():assert e.execute("03")["reserve"]==1
def test_expensive():assert e.execute("04")["reserve"]==5
def test_invalid():assert c.post("/api/optimisation/10/01",json={}).status_code==422
def test_pages():
 for url in ["/optimisation","/optimisation/10","/optimisation/10/explain"]:assert c.get(url).status_code==200
 assert 'href="/optimisation/10"' in c.get("/optimisation").text
 assert c.get("/health").json()["optimisation_algorithms"]==10
