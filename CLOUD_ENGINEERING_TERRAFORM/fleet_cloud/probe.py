"""Real cloud smoke tests, run in a deployed application pod."""
import json, math, uuid
import psycopg
from .main import cache, original_run, run, endpoints, runtime
from .postgres import connect, db
from WEB_APP import models

def main():
    with connect() as c:
        assert c.execute("SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()").fetchone()["ssl"]
    try:
        with connect() as c:
            c.execute("CREATE TABLE fleet_forbidden_probe(id int)")
    except psycopg.errors.InsufficientPrivilege:
        print("PostgreSQL TLS and runtime DDL denial PASS")
    else:
        raise AssertionError("Runtime role unexpectedly has DDL privileges")
    with connect() as c:
        try:
            token = "probe-" + uuid.uuid4().hex
            i = c.execute("INSERT INTO customers(name,location) VALUES (%s,%s) RETURNING id", (token,"Synthetic")).fetchone()["id"]
            assert c.execute("SELECT name FROM customers WHERE id=%s",(i,)).fetchone()["name"] == token
        finally:
            c.rollback()
    print("RDS rollback-only write/read PASS")
    key = "fleet:probe:" + uuid.uuid4().hex
    cache.setex(key, 30, "ok")
    assert cache.get(key) == "ok"
    cache.delete(key)
    print("Encrypted Redis read/write PASS")
    for n in range(1,23):
        models.verify_artifact(n)
    print("22 primary supplied artifact checksums PASS")
    for n in (1,4):
        data = models.defaults(n)
        expected = original_run(n,data)
        response=runtime.invoke_endpoint(EndpointName=endpoints[n],Body=json.dumps(data).encode(),ContentType="application/json",Accept="application/json")
        observed=json.loads(response["Body"].read())
        assert set(observed) == set(expected)
        assert all(math.isclose(float(observed[k]),float(expected[k]),rel_tol=1e-8,abs_tol=1e-8) for k in expected)
        assert all(math.isclose(float(run(n,data)[k]),float(expected[k]),rel_tol=1e-8,abs_tol=1e-8) for k in expected)
        print(f"ML{n:02d} SageMaker / local numerical parity PASS")
    print("Fleet cloud smoke suite PASS")
if __name__ == "__main__":
    main()
