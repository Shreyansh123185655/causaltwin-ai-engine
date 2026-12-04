"""FastAPI Backend + WebSocket Real-Time Stream for SenseFusion."""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import SenseFusionEngine
from .schema import MODALITIES
from .simulator import FAILURE_MODES


engine: Optional[SenseFusionEngine] = None


def get_engine() -> SenseFusionEngine:
    global engine
    if engine is None:
        engine = SenseFusionEngine()
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="SenseFusion API",
    description="AI for Missing-Sensor Intelligence with Strict Provenance & Uncertainty Quantification",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FailRequest(BaseModel):
    modality: str = Field(..., description=f"One of {MODALITIES}")
    mode: str = Field(..., description=f"One of {FAILURE_MODES}")
    duration: int = Field(40, ge=5, le=500)
    delay: int = Field(0, ge=0, le=100)


class RestoreRequest(BaseModel):
    modality: str = Field(..., description=f"One of {MODALITIES}")


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "step": eng.sim.step_idx,
        "temperature": eng.uncertainty.temperature,
    }


@app.get("/state")
def get_latest_state() -> Dict[str, Any]:
    eng = get_engine()
    if eng.latest_state is None:
        return eng.step_once().to_dict()
    return eng.latest_state.to_dict()


@app.post("/tick")
def advance_tick(steps: int = 1) -> Dict[str, Any]:
    eng = get_engine()
    steps = max(1, min(steps, 50))
    last = None
    for _ in range(steps):
        last = eng.step_once()
    return {
        "latest": last.to_dict() if last else None,
        "history": eng.history[-160:],
        "audits": eng.recalibration.audits[-10:],
        "events": eng.recalibration.events[-20:],
    }


@app.get("/history")
def get_history(limit: int = 160) -> Dict[str, Any]:
    eng = get_engine()
    return {
        "history": eng.history[-limit:],
        "audits": eng.recalibration.audits[-15:],
        "events": eng.recalibration.events[-30:],
    }


@app.post("/fail")
def inject_failure(req: FailRequest) -> Dict[str, Any]:
    eng = get_engine()
    try:
        return eng.inject_failure(req.modality, req.mode, req.duration, req.delay)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/restore")
def restore_sensor(req: RestoreRequest) -> Dict[str, Any]:
    eng = get_engine()
    if req.modality not in MODALITIES:
        raise HTTPException(status_code=400, detail=f"Unknown modality '{req.modality}'")
    return eng.restore_modality(req.modality)


@app.post("/scenario/{name}")
def trigger_scenario(name: str) -> Dict[str, Any]:
    eng = get_engine()
    try:
        return eng.run_scenario(name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/reset")
def reset_simulation() -> Dict[str, Any]:
    eng = get_engine()
    state = eng.reset()
    return {"status": "reset", "latest": state.to_dict()}


@app.get("/audit")
def get_audits() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "live_audits": eng.recalibration.audits,
        "persisted_audits": eng.store.list_audits(limit=30),
        "events": eng.recalibration.events[-40:],
    }


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    eng = get_engine()
    return eng.get_metrics()


@app.websocket("/stream")
async def stream_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    eng = get_engine()
    try:
        while True:
            state = eng.step_once()
            await websocket.send_json(state.to_dict())
            await asyncio.sleep(0.20)  # 5 Hz telemetry
    except WebSocketDisconnect:
        return
