"""Unit & Integration Tests for CausalTwin AI Engine."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.causal_discovery import DynamicCausalEngine
from backend.main import app
from backend.recommender import MinimalInterventionEngine
from backend.scm_twin import train_causal_twin
from backend.simulator import CausalPlantSim


def test_scm_oracle_separates_causal_knob_from_spurious_fan():
    sim = CausalPlantSim(seed=10)
    sim.inject_fault("coolant_starvation", start=15, duration=40)
    for _ in range(45):
        tick = sim.step_live()
    state = tick["values"]
    assert state["failure_risk"] > 0.45

    # Intervening on spurious cabinet_fan_rpm during ongoing fault should NOT reduce failure_risk
    _, fan_risk = CausalPlantSim.simulate_do_oracle(
        state, {"cabinet_fan_rpm": state["cabinet_fan_rpm"] * 0.65}, active_fault="coolant_starvation", horizon=15
    )
    # Intervening on causal coolant_flow overrides fault and strongly reduces failure_risk
    _, cool_risk = CausalPlantSim.simulate_do_oracle(
        state, {"coolant_flow": 24.0}, active_fault="coolant_starvation", horizon=15
    )
    assert cool_risk < state["failure_risk"] - 0.25
    assert fan_risk > cool_risk + 0.20


def test_dynamic_causal_discovery_rejects_decoy():
    sim = CausalPlantSim(seed=11)
    sim.inject_fault("coolant_starvation", start=200, duration=60)
    sim.inject_fault("bearing_dry_run", start=600, duration=60)
    df = sim.generate(n_steps=1400, include_random_explorations=True)
    ce = DynamicCausalEngine()
    ce.fit(df, seed=11)
    metrics = ce.evaluate_graph_recovery()
    assert metrics["f1"] >= 0.70

    fan_row = next(c for c in ce.cor_vs_cause if c.variable == "cabinet_fan_rpm")
    assert abs(fan_row.obs_correlation) > 0.25
    assert fan_row.classification == "DOWNSTREAM_SYMPTOM"


def test_twin_do_simulation_and_minimal_recommender():
    s_tr = CausalPlantSim(seed=10)
    s_tr.inject_fault("coolant_starvation", start=250, duration=55)
    s_tr.inject_fault("bearing_dry_run", start=650, duration=55)
    df = s_tr.generate(n_steps=1200, include_random_explorations=True)
    twin, ce = train_causal_twin(df, epochs=40, seed=10)
    rec_eng = MinimalInterventionEngine(safe_risk_threshold=0.25)

    sim = CausalPlantSim(seed=30)
    sim.inject_fault("coolant_starvation", start=15, duration=40)
    for _ in range(45):
        tick = sim.step_live()
    cur = tick["values"]

    best, decoy = rec_eng.recommend(twin, cur, horizon=15, n_passes=10)
    assert best.risk_reduction > 0.20
    assert abs(decoy.risk_reduction) < 0.08


def test_fastapi_endpoints_and_websocket():
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r_fail = client.post("/fail", json={"scenario": "spurious_fan_trap", "duration": 30})
        assert r_fail.status_code == 200

        r_tick = client.post("/tick?steps=18")
        assert r_tick.status_code == 200
        latest = r_tick.json()["latest"]
        assert latest["failure_prob"] > 0.30
        assert latest["recommendation"] is not None

        r_wi = client.post("/whatif", json={"interventions": {"coolant_flow": 2.20}, "horizon": 15})
        assert r_wi.status_code == 200
        assert r_wi.json()["intervention"]["risk_reduction"] > 0.15

        r_ch = client.post("/challenge/verify", json={"interventions": latest["recommendation"]["interventions"], "horizon": 15})
        assert r_ch.status_code == 200
        assert "oracle_risk_after" in r_ch.json()["result"]

        r_pub = client.post("/public-benchmark", json={"row_idx": 5, "rot_speed_delta_pct": 0.15, "mask_torque": True})
        assert r_pub.status_code == 200
        assert "reconstructed_torque_nm" in r_pub.json()

        with client.websocket_connect("/stream") as ws:
            msg = ws.receive_json()
            assert "edges" in msg and "cor_vs_cause" in msg
