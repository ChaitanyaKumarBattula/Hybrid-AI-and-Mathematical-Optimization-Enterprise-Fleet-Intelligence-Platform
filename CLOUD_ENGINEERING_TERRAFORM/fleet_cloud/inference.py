"""SageMaker BYOC: model archive is mounted at /opt/ml/model.
Actual supplied ML01/ML04 pipelines, not retrained or stubbed.
"""
import os, json, hashlib
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Body
from WEB_APP import models as m
from contextlib import asynccontextmanager

MODEL = int(os.environ.get("MODEL_ID", "ML01")[2:])
if MODEL not in (1,4):
    raise RuntimeError("Unsupported model")
model = None
@asynccontextmanager
async def lifespan(app):
    global model
    folder = Path(os.environ.get("MODEL_DIR", "/opt/ml/model"))
    p = folder / "pipeline.joblib"
    meta = json.loads((folder / "metadata.json").read_text())
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != meta["artifact_sha256"]:
        raise RuntimeError("Model artifact checksum mismatch")
    model = joblib.load(p)
    m.schema(MODEL)
    yield

app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
@app.get("/ping")
@app.post("/ping")
def ping():
    if model is None:
        raise HTTPException(503, "Model loading")
    return {"status": "ready"}
@app.post("/invocations")
def invoke(data: dict = Body(...)):
    try:
        values = m.validate(MODEL, data)
        prediction = float(model.predict(pd.DataFrame([values]))[0])
        return {"travel_minutes" if MODEL == 1 else "fuel_litres": prediction}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
