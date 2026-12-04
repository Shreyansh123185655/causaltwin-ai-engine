"""FastAPI Backend + WebSocket Stream for CausalTwin."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import CausalTwinEngine
from .simulator import FAULT_SCENARIOS


engine: Optional[CausalTwinEngine] = None


def get_engine() -> CausalTwinEngine:
    global engine
    if engine is None:
        engine = CausalTwinEngine()
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="CausalTwin AI Engine",
    description="Dynamic Causal Digital Twin with Do-Calculus What-If Simulation & Minimal Interventions",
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


class FaultRequest(BaseModel):
    scenario: str = Field(..., description=f"One of {FAULT_SCENARIOS}")
    duration: int = Field(50, ge=10, le=300)


class WhatIfRequest(BaseModel):
    interventions: Dict[str, float]
    horizon: int = Field(15, ge=3, le=40)


class PublicBenchRequest(BaseModel):
    row_idx: int = 0
    rot_speed_delta_pct: float = 0.0
    mask_torque: bool = False


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    eng = get_engine()
    return {"status": "ok", "step": eng.sim.step_idx, "temperature": eng.temperature}


@app.get("/state")
def get_state() -> Dict[str, Any]:
    eng = get_engine()
    if eng.latest_state is None:
        return eng.step_once().to_dict()
    return eng.latest_state.to_dict()


@app.post("/tick")
def advance_tick(steps: int = 1) -> Dict[str, Any]:
    eng = get_engine()
    steps = max(1, min(steps, 40))
    last = None
    for _ in range(steps):
        last = eng.step_once()
    return {
        "latest": last.to_dict() if last else None,
        "history": eng.history[-120:],
        "events": eng.events_log[-25:],
        "scoreboard": eng.challenge_stats,
    }


@app.get("/history")
def get_history(limit: int = 120) -> Dict[str, Any]:
    eng = get_engine()
    return {
        "latest": eng.latest_state.to_dict() if eng.latest_state else eng.step_once().to_dict(),
        "history": eng.history[-limit:],
        "events": eng.events_log[-30:],
        "scoreboard": eng.challenge_stats,
    }


@app.post("/fail")
def inject_fault(req: FaultRequest) -> Dict[str, Any]:
    eng = get_engine()
    try:
        return eng.inject_fault(req.scenario, req.duration)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/whatif")
def what_if(req: WhatIfRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.simulate_what_if(req.interventions, horizon=req.horizon)


@app.post("/intervene")
def apply_live_intervention(req: WhatIfRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.apply_intervention(req.interventions)


@app.post("/challenge/verify")
def verify_challenge(req: WhatIfRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.verify_challenge_oracle(req.interventions)


@app.post("/rediscover")
def rediscover_graph() -> Dict[str, Any]:
    eng = get_engine()
    return eng.rediscover_from_live_buffer()


@app.post("/reset")
def reset_demo() -> Dict[str, Any]:
    eng = get_engine()
    st = eng.reset()
    return {"status": "reset", "latest": st.to_dict()}


@app.get("/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    eng = get_engine()
    return eng.get_benchmarks()


@app.post("/public-benchmark")
def public_benchmark(req: PublicBenchRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.public_benchmark_summary(
        row_idx=req.row_idx,
        rot_speed_delta_pct=req.rot_speed_delta_pct,
        mask_torque=req.mask_torque,
    )


@app.websocket("/stream")
async def stream_twin(websocket: WebSocket) -> None:
    await websocket.accept()
    eng = get_engine()
    try:
        while True:
            st = eng.step_once()
            await websocket.send_json(st.to_dict())
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return
