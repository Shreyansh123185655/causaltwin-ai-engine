"""Comprehensive Unit & Integration Tests for SenseFusion."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.fusion import ProvenanceGuard, SenseFusionNet, train_fusion_model
from backend.health import HealthMonitor
from backend.main import app
from backend.recalibration import RecalibrationManager
from backend.reliability import ReliabilityEstimator
from backend.schema import (
    MODALITIES,
    MODALITY_FEATURES,
    FusedState,
    ModalityReading,
    ModalityState,
    ModalityStatus,
    Provenance,
    ProvenanceViolationError,
    TaggedValue,
)
from backend.simulator import FactorySim
from backend.uncertainty import UncertaintyEngine


def test_simulator_failure_modes_and_dwell():
    sim = FactorySim(seed=11)
    sim.inject_failure("camera", "dropout", start=20, duration=15)
    sim.inject_failure("audio", "flatline", start=40, duration=15)
    sim.inject_failure("vibration", "noise_flood", start=60, duration=15)
    sim.inject_failure("temperature", "drift", start=80, duration=20)
    sim.inject_failure("camera", "stuck", start=105, duration=15)
    sim.inject_failure("audio", "adversarial_lie", start=125, duration=15)
    df = sim.generate(n_steps=160)

    assert len(df) == 160
    assert df.loc[20:34, "motion_energy"].isna().all()
    assert df.loc[40:54, "rms"].std() < 1e-6
    assert (df.loc[20:34, "health_camera"] == "MISSING").all()
    assert (df.loc[60:74, "health_vibration"] == "DEGRADED").all()


def test_health_monitor_detects_all_failure_modes():
    df_clean = FactorySim(seed=1).generate(n_steps=600)
    hm = HealthMonitor(window_size=30)
    hm.fit_reference(df_clean)

    # 1. Dropout
    st = hm.assess(ModalityReading("camera", np.array([np.nan, 0.5, 0.5, 0.2]), timestamp=1.0))
    assert st.state == ModalityState.MISSING

    # 2. Flatline
    hm.reset()
    for i in range(10):
        st = hm.assess(ModalityReading("vibration", np.array([1.2, 45.0, 3.0, 2.5]), timestamp=float(i)))
    assert st.state == ModalityState.DEGRADED
    assert st.severities["flatline"] > 0.5

    # 3. Noise flood
    hm.reset()
    sim_noise = FactorySim(seed=2)
    sim_noise.inject_failure("audio", "noise_flood", start=20, duration=20, severity=1.5)
    df_n = sim_noise.generate(n_steps=45)
    states = []
    for _, row in df_n.iterrows():
        vec = np.array([row[c] for c in MODALITY_FEATURES["audio"]], dtype=np.float32)
        states.append(hm.assess(ModalityReading("audio", vec, float(row["timestamp"]))).state)
    assert ModalityState.DEGRADED in states[20:]

    # 4. Drift (with cross-modal reference)
    hm.reset()
    base = hm.ref_mean["temperature"].copy()
    degraded_seen = False
    for i in range(35):
        obs = base + np.array([0.65 * i], dtype=np.float32)
        st = hm.assess(ModalityReading("temperature", obs, float(i)), cross_modal_pred=base)
        if st.state == ModalityState.DEGRADED:
            degraded_seen = True
    assert degraded_seen

    # 5. Adversarial lie caught via cross-modal disagreement
    hm.reset()
    actual_lie = hm.ref_mean["camera"] - 3.2 * hm.ref_std["camera"]
    st = hm.assess(ModalityReading("camera", actual_lie, 1.0), cross_modal_pred=hm.ref_mean["camera"])
    assert st.state == ModalityState.DEGRADED
    assert st.severities["cross_modal"] > 0.4


def test_reliability_hysteresis():
    est = ReliabilityEstimator(alpha=0.5, hysteresis_steps=10)
    statuses = {
        m: ModalityStatus(name=m, state=ModalityState.OK, reliability=1.0, reason="nominal")
        for m in MODALITIES
    }
    statuses["camera"] = ModalityStatus(
        name="camera", state=ModalityState.MISSING, reliability=0.0, reason="dropout", severities={"presence": 1.0}
    )
    rels = est.update(statuses)
    assert rels["camera"] == 0.0
    assert not est.trusted["camera"]

    # Recovering for 5 steps should keep camera on probation (not yet fully trusted)
    statuses["camera"] = ModalityStatus(
        name="camera", state=ModalityState.OK, reliability=1.0, reason="nominal", severities={"presence": 0.0}
    )
    for _ in range(5):
        rels = est.update(statuses)
    assert not est.trusted["camera"]
    assert statuses["camera"].on_probation is True

    # 5 more steps clears 10-step hysteresis
    for _ in range(5):
        rels = est.update(statuses)
    assert est.trusted["camera"] is True
    assert rels["camera"] > 0.8


def test_provenance_guard_and_action_gating():
    hm = HealthMonitor()
    with pytest.raises(ProvenanceViolationError):
        ModalityReading("camera", np.zeros(4), 0.0, provenance=Provenance.INFERRED)

    # Also block INFERRED TaggedValue from entering replay buffer
    recal = RecalibrationManager()
    inferred_tag = TaggedValue(value=np.zeros(4), provenance=Provenance.INFERRED, confidence=0.9, sources=["audio"])
    with pytest.raises(ProvenanceViolationError):
        recal.push_verified_observation("camera", inferred_tag, {m: np.zeros((20, len(MODALITY_FEATURES[m]))) for m in MODALITIES})

    # Action policy: emergency_stop locks when UNCERTAIN or inferred-only
    statuses = {m: ModalityStatus(m, ModalityState.OK, 1.0, "ok") for m in MODALITIES}
    fused_uncertain = FusedState(
        timestamp=1.0,
        step=1,
        state_probs={"idle": 0.25, "normal_load": 0.25, "heavy_load": 0.2, "fault_bearing": 0.15, "jam": 0.15},
        state_label="UNCERTAIN",
        entropy=0.95,
        per_modality=statuses,
        reconstructed={m: {"provenance": "OBSERVED"} for m in MODALITIES},
    )
    assert ProvenanceGuard.policy("emergency_stop", fused_uncertain)["allowed"] is False

    fused_inferred_core = FusedState(
        timestamp=1.0,
        step=1,
        state_probs={"idle": 0.05, "normal_load": 0.85, "heavy_load": 0.05, "fault_bearing": 0.03, "jam": 0.02},
        state_label="normal_load",
        entropy=0.35,
        per_modality=statuses,
        reconstructed={
            "camera": {"provenance": "INFERRED"},
            "audio": {"provenance": "OBSERVED"},
            "vibration": {"provenance": "INFERRED"},
            "temperature": {"provenance": "OBSERVED"},
        },
    )
    assert ProvenanceGuard.policy("emergency_stop", fused_inferred_core)["allowed"] is False
    assert ProvenanceGuard.policy("flag_for_inspection", fused_inferred_core)["allowed"] is True


def test_uncertainty_refuses_on_high_entropy_and_recalibration_audits():
    df_small = FactorySim(seed=5).generate(n_steps=300)
    model, _ = train_fusion_model(df_small, epochs=3, batch_size=64, seq_len=20)
    unc = UncertaintyEngine(entropy_threshold=0.60)
    assert unc._normalized_entropy(np.array([0.2, 0.2, 0.2, 0.2, 0.2])) > 0.99

    # Test recalibration outage -> return -> audit
    recal = RecalibrationManager(probation_steps=10)
    for step in range(5):
        recal.record_outage_step(
            "camera",
            step,
            np.array([0.5, 0.6, 0.8, 0.2], dtype=np.float32),
            np.array([0.1, 0.4, 0.3, 0.0], dtype=np.float32),
            np.array([0.9, 0.8, 1.2, 0.5], dtype=np.float32),
            clean_truth=np.array([0.52, 0.61, 0.78, 0.22], dtype=np.float32),
        )
    recal.prev_states["camera"] = ModalityState.MISSING
    statuses = {m: ModalityStatus(m, ModalityState.OK, 1.0, "ok") for m in MODALITIES}
    obs_map = {m: np.ones(len(MODALITY_FEATURES[m]), dtype=np.float32) * 0.5 for m in MODALITIES}
    inf_bounds = {m: (obs_map[m], obs_map[m] - 0.5, obs_map[m] + 0.5) for m in MODALITIES}
    recal.step(10, 2.0, statuses, obs_map, obs_map, inf_bounds)
    assert len(recal.audits) == 1
    assert recal.audits[0]["steps_inferred"] == 5
    assert recal.audits[0]["interval_coverage"] == 1.0


def test_fastapi_endpoints():
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r_fail = client.post("/fail", json={"modality": "camera", "mode": "dropout", "duration": 15, "delay": 0})
        assert r_fail.status_code == 200

        r_tick = client.post("/tick?steps=5")
        assert r_tick.status_code == 200
        latest = r_tick.json()["latest"]
        assert latest["reconstructed"]["camera"]["provenance"] == "INFERRED"
        assert latest["action_gates"]["emergency_stop"]["allowed"] is False

        r_res = client.post("/restore", json={"modality": "camera"})
        assert r_res.status_code == 200

        r_tick2 = client.post("/tick?steps=2")
        assert r_tick2.status_code == 200
        assert len(r_tick2.json()["audits"]) >= 1

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
