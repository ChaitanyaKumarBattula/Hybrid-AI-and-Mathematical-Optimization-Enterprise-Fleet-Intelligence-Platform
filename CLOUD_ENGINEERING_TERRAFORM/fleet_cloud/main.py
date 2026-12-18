"""Cloud-only FastAPI entrypoint: existing routes with RDS and hosted models."""
import base64, hashlib, hmac, json, os, logging
from fastapi import Request
from fastapi.responses import JSONResponse
import boto3
import redis
from botocore.config import Config
from WEB_APP import operations, models
from .postgres import db

operations.db = db  # must precede importing WEB_APP.main and its centres router
original_run = models.run
endpoints = {1: os.environ["ML01_ENDPOINT"], 4: os.environ["ML04_ENDPOINT"]}
runtime = boto3.client("sagemaker-runtime", region_name=os.environ["AWS_REGION"],
                       config=Config(connect_timeout=5, read_timeout=65, retries={"max_attempts":2}))
cache = redis.Redis(host=os.environ["REDIS_HOST"], port=6379, password=os.environ["REDIS_PASSWORD"],
                    ssl=True, ssl_cert_reqs="required", ssl_check_hostname=True,
                    socket_connect_timeout=2, socket_timeout=2, decode_responses=True)

def run(n, payload):
    if n not in endpoints:
        return original_run(n, payload)
    clean = models.validate(n, payload)
    body = json.dumps(clean, sort_keys=True, separators=(",",":"))
    key = "fleet:inference:" + hashlib.sha256((endpoints[n] + models.meta(n)["artifact_sha256"] + body).encode()).hexdigest()
    try:
        value = cache.get(key)
        if value is not None:
            return json.loads(value)
    except (redis.RedisError, ValueError):
        logging.warning("Inference cache read unavailable; invoking endpoint")
    response = runtime.invoke_endpoint(EndpointName=endpoints[n], Body=body.encode(),
                                       ContentType="application/json", Accept="application/json")
    result = json.loads(response["Body"].read())
    try:
        cache.setex(key, 60, json.dumps(result))
    except redis.RedisError:
        logging.warning("Inference cache write unavailable")
    return result

models.run = run
from WEB_APP.main import app

# The original /health/ is /health; the ALB also accepts the slash variant.
@app.get("/health/")
def cloud_ready():
    try:
        with db() as c:
            c.execute("SELECT 1").fetchone()
        cache.ping()
        return {"status":"ready","database":"PostgreSQL","cache":"Redis","models":22}
    except Exception:
        return JSONResponse({"status":"unavailable"},status_code=503)

@app.middleware("http")
async def authenticate(request: Request, call_next):
    if request.method in ("GET","HEAD") and request.url.path == "/health/":
        return await call_next(request)
    header = request.headers.get("authorization","")
    try:
        scheme, value = header.split(" ",1)
        user, password = base64.b64decode(value, validate=True).decode().split(":",1)
        valid = scheme.lower()=="basic" and hmac.compare_digest(user.encode(), b"fleet") and hmac.compare_digest(password.encode(), os.environ["DEMO_PASSWORD"].encode())
    except (ValueError, UnicodeError):
        valid = False
    if not valid:
        return JSONResponse({"detail":"Authentication required"},status_code=401,
                            headers={"WWW-Authenticate":'Basic realm="Fleet demo", charset="UTF-8"',"Cache-Control":"no-store"})
    if request.method not in ("GET","HEAD","OPTIONS") and request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"detail":"Cross-site request denied"},status_code=403)
    res = await call_next(request)
    res.headers["Cache-Control"]="no-store"
    res.headers["X-Content-Type-Options"]="nosniff"
    res.headers["X-Frame-Options"]="DENY"
    return res
