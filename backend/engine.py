"""Thread-safe Runtime Orchestration Engine for SenseFusion."""

from __future__ import annotations

import json
import pickle
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from .db import EventStore
from .fusion import ProvenanceGuard, SenseFusionNet, load_checkpoint
from .health import HealthMonitor
from .recalibration import RecalibrationManager
from .reliability import ReliabilityEstimator
from .schema import MODALITIES, MODALITY_FEATURES, FusedState, ModalityState, Provenance
from .simulator import FactorySim
from .train import MODELS_DIR, DATA_DIR, run_training
from .uncertainty import UncertaintyEngine


class SenseFusionEngine:
    """End-to-end stateful real-time fusion pipeline with thread-safe controls."""

    def __init__(self, seed: int = 2026) -> None:
        self.lock = threading.RLock()
        self.device = torch.device("cpu")
        self.seed = seed
        self.sim = FactorySim(seed=seed, dt_seconds=0.2)
        self.health = HealthMonitor(window_size=30)
        self.reliability = ReliabilityEstimator(alpha=0.3, hysteresis_steps=10)
        self.uncertainty = UncertaintyEngine(entropy_threshold=0.60, temperature=1.0)
        self.recalibration = RecalibrationManager(probation_steps=10, overlap_steps=15, handoff_steps=5)
        self.store = EventStore()

        self.model: Optional[SenseFusionNet] = None
        self.calib_curve: Dict[str, Any] = {}
        self.eval_metrics: Dict[str, Any] = {}
        self.latest_state: Optional[FusedState] = None
        self.history: List[Dict[str, Any]] = []
        self._seen_event_count = 0
        self._seen_audit_count = 0

        self._load_or_train()
        self._init_buffers()
        # Warm up 20 clean baseline steps so history and rolling windows are populated on startup
        for _ in range(22):
            self.step_once()

    def _load_or_train(self) -> None:
        ckpt_path = MODELS_DIR / "sensefusion.pt"
        art_path = MODELS_DIR / "artifacts.pkl"
        if not ckpt_path.exists() or not art_path.exists():
            run_training(epochs=20, n_train_steps=5000)

        self.model, extra = load_checkpoint(ckpt_path, device=self.device)
        with open(art_path, "rb") as f:
            art = pickle.load(f)

        self.health.ref_mean = art["health_ref_mean"]
        self.health.ref_std = art["health_ref_std"]
        self.health.ref_diff_std = art["health_ref_diff_std"]
        self.health.ref_q05 = art["health_ref_q05"]
        self.health.ref_q95 = art["health_ref_q95"]
        self.health._fitted = True

        self.reliability.calibrator = art.get("reliability_calibrator")
        self.reliability.calib_raw = art.get("calib_raw", [])
        self.reliability.calib_emp = art.get("calib_emp", [])
        self.calib_curve = art.get("calib_curve", self.reliability.reliability_curve())

        self.uncertainty.temperature = float(art.get("temperature", extra.get("temperature", 1.0)))
        cov = art.get("coverage_report", extra.get("coverage_report", {}))
        if cov:
            self.uncertainty._pre_calib_coverage = float(cov.get("pre_calibration_empirical", 0.95))
            self.uncertainty._post_calib_coverage = float(cov.get("post_calibration_empirical", 0.95))
            self.uncertainty._per_modality_coverage = cov.get("per_modality", {m: 0.95 for m in MODALITIES})

        eval_path = DATA_DIR / "evaluation_metrics.json"
        if eval_path.exists():
            with open(eval_path) as f:
                self.eval_metrics = json.load(f)
        elif "subset_metrics" in extra:
            self.eval_metrics = {"subset_metrics": extra["subset_metrics"], "calibration": cov}

    def _init_buffers(self) -> None:
        seq_len = self.model.seq_len if self.model else 20
        self.seq_len = seq_len
        self.raw_seq: Dict[str, np.ndarray] = {
            m: np.tile(self.health.ref_mean[m], (seq_len, 1)).astype(np.float32)
            for m in MODALITIES
        }
        self.mask_seq = np.ones((seq_len, len(MODALITIES)), dtype=np.float32)
        self.rel_seq = np.ones((seq_len, len(MODALITIES)), dtype=np.float32)
        self._warmed_steps = 0

    def reset(self) -> FusedState:
        with self.lock:
            self.sim.reset(seed=self.seed)
            self.health.reset()
            self.reliability.reset()
            self.recalibration.reset()
            self.history.clear()
            self._seen_event_count = 0
            self._seen_audit_count = 0
            self._init_buffers()
            for _ in range(22):
                state = self.step_once()
            return state

    def inject_failure(self, modality: str, mode: str, duration: int = 40, delay: int = 0) -> Dict[str, Any]:
        with self.lock:
            start = self.sim.step_idx + max(0, int(delay))
            spec = self.sim.inject_failure(modality=modality, mode=mode, start=start, duration=int(duration))
            msg = f"Injected {mode} on {modality} (step {spec.start}..{spec.end})"
            self.recalibration.events.append(
                {
                    "step": self.sim.step_idx,
                    "timestamp": self.sim.step_idx * self.sim.dt_seconds,
                    "modality": modality,
                    "type": "FAILURE_INJECTED",
                    "message": msg,
                }
            )
            self._flush_logs()
            return {"status": "scheduled", "modality": modality, "mode": mode, "start": spec.start, "end": spec.end}

    def restore_modality(self, modality: str) -> Dict[str, Any]:
        with self.lock:
            self.sim.clear_failure(modality, at_step=self.sim.step_idx)
            return {"status": "restored", "modality": modality, "at_step": self.sim.step_idx}

    def run_scenario(self, name: str) -> Dict[str, Any]:
        with self.lock:
            cur = self.sim.step_idx
            if name == "cam_blackout":
                self.sim.inject_failure("camera", "dropout", start=cur, duration=40)
                desc = "Camera blackout for 40 steps; remaining modalities infer vision state."
            elif name == "mic_noise_then_vib_loss":
                self.sim.inject_failure("audio", "noise_flood", start=cur, duration=55)
                self.sim.inject_failure("vibration", "dropout", start=cur + 12, duration=38)
                desc = "Audio noise flood followed by vibration dropout -> entropy rises, UNCERTAIN & action locks."
            elif name == "double_failure":
                self.sim.inject_failure("camera", "dropout", start=cur, duration=45)
                self.sim.inject_failure("vibration", "flatline", start=cur + 4, duration=40)
                desc = "Compound outage: camera dropout + vibration flatline."
            elif name == "adversarial_cam_lie":
                self.sim.inject_failure("camera", "adversarial_lie", start=cur, duration=45)
                desc = "Adversarial camera outputs plausible 'idle' values during active load; caught by cross-modal check."
            elif name == "drift_and_recover":
                self.sim.inject_failure("temperature", "drift", start=cur, duration=50)
                desc = "Progressive temperature drift detected via cross-modal CUSUM and offset-corrected on recovery."
            else:
                raise ValueError(f"Unknown scenario '{name}'")

            self.recalibration.events.append(
                {
                    "step": cur,
                    "timestamp": cur * self.sim.dt_seconds,
                    "modality": "system",
                    "type": "SCENARIO_STARTED",
                    "message": f"Scenario '{name}': {desc}",
                }
            )
            self._flush_logs()
            return {"scenario": name, "description": desc, "start_step": cur}

    def _flush_logs(self) -> None:
        while self._seen_event_count < len(self.recalibration.events):
            ev = self.recalibration.events[self._seen_event_count]
            self.store.log_event(
                step=int(ev["step"]),
                modality=str(ev["modality"]),
                event_type=str(ev["type"]),
                message=str(ev["message"]),
            )
            self._seen_event_count += 1

        while self._seen_audit_count < len(self.recalibration.audits):
            aud = self.recalibration.audits[self._seen_audit_count]
            self.store.log_audit(aud)
            self._seen_audit_count += 1

    def step_once(self) -> FusedState:
        with self.lock:
            t0 = time.perf_counter()
            tick = self.sim.step_live()
            t1 = time.perf_counter()

            step_idx = int(tick["step"])
            timestamp = float(tick["timestamp"])
            readings = tick["readings"]
            observed_map = dict(tick["observed_features"])
            clean_map = tick["clean_features"]
            true_state = str(tick["true_state"])

            # Apply any learned post-recovery bias offset before health assessment
            for mod in MODALITIES:
                observed_map[mod] = self.recalibration.apply_bias_offset(mod, observed_map[mod])
                readings[mod].features = observed_map[mod]

            # 1. Cross-modal expectations + HealthMonitor.assess (enforces ProvenanceGuard)
            cross_preds: Dict[str, np.ndarray] = {}
            statuses = {}
            for mod in MODALITIES:
                cm_pred = None
                if self._warmed_steps >= self.seq_len:
                    cm_pred, _ = self.model.predict_cross_modal(
                        self.raw_seq, self.mask_seq, self.rel_seq, mod, device=self.device
                    )
                    cross_preds[mod] = cm_pred
                statuses[mod] = self.health.assess(readings[mod], cross_modal_pred=cm_pred)
            t2 = time.perf_counter()

            # 2. Continuous ReliabilityEstimator
            rels = self.reliability.update(statuses, self.health.last_cross_residuals)
            t3 = time.perf_counter()

            # 3. Update rolling sequence tensors
            new_mask = np.array(
                [0.0 if statuses[m].state == ModalityState.MISSING else 1.0 for m in MODALITIES],
                dtype=np.float32,
            )
            new_rel = np.array([rels[m] for m in MODALITIES], dtype=np.float32)

            for mod in MODALITIES:
                self.raw_seq[mod] = np.roll(self.raw_seq[mod], -1, axis=0)
                vec = observed_map[mod]
                self.raw_seq[mod][-1] = np.where(np.isfinite(vec), vec, 0.0)
            self.mask_seq = np.roll(self.mask_seq, -1, axis=0)
            self.mask_seq[-1] = new_mask
            self.rel_seq = np.roll(self.rel_seq, -1, axis=0)
            self.rel_seq[-1] = new_rel
            self._warmed_steps += 1

            # 4. MC Dropout + Heteroscedastic UncertaintyEngine
            fused = self.uncertainty.predict(
                model=self.model,
                raw_inputs_seq=self.raw_seq,
                masks_seq=self.mask_seq,
                rels_seq=self.rel_seq,
                statuses=statuses,
                n_passes=20,
                timestamp=timestamp,
                step=step_idx,
                true_state=true_state,
                device=self.device,
            )
            t4 = time.perf_counter()

            # 5. RecalibrationManager step + outage audit + smooth handoff + verified replay
            inferred_bounds = {}
            for mod in MODALITIES:
                fnames = MODALITY_FEATURES[mod]
                rec = fused.reconstructed[mod]
                inf_m = np.array([rec["inferred_values"][f] for f in fnames], dtype=np.float32)
                inf_l = np.array([rec["lower"][f] for f in fnames], dtype=np.float32)
                inf_h = np.array([rec["upper"][f] for f in fnames], dtype=np.float32)
                inferred_bounds[mod] = (inf_m, inf_l, inf_h)
                if mod not in cross_preds:
                    cross_preds[mod] = inf_m

            blend_overrides = self.recalibration.step(
                step_idx=step_idx,
                timestamp=timestamp,
                statuses=statuses,
                observed_map=observed_map,
                cross_modal_preds=cross_preds,
                inferred_bounds=inferred_bounds,
                ref_stds=self.health.ref_std,
                clean_map=clean_map,
            )

            # Apply 5-step smooth handoff display blend if recovering
            if blend_overrides:
                for mod, (prev_inf, alpha_obs) in blend_overrides.items():
                    fnames = MODALITY_FEATURES[mod]
                    raw_cur = observed_map[mod]
                    if np.isfinite(raw_cur).all():
                        blended = alpha_obs * raw_cur + (1.0 - alpha_obs) * prev_inf
                        fused.reconstructed[mod]["values"] = {
                            f: float(blended[i]) for i, f in enumerate(fnames)
                        }

            # Push strictly verified OBSERVED data into replay buffer
            for mod in MODALITIES:
                if statuses[mod].state == ModalityState.OK and statuses[mod].reliability >= 0.80:
                    tagged = ProvenanceGuard.wrap_value(
                        value=observed_map[mod],
                        provenance=Provenance.OBSERVED,
                        confidence=statuses[mod].reliability,
                        sources=[mod],
                        timestamp=timestamp,
                    )
                    self.recalibration.push_verified_observation(mod, tagged, self.raw_seq)

            self._flush_logs()
            t5 = time.perf_counter()

            fused.latency_ms = {
                "simulator": round((t1 - t0) * 1000.0, 2),
                "health": round((t2 - t1) * 1000.0, 2),
                "reliability": round((t3 - t2) * 1000.0, 2),
                "fusion_uncertainty": round((t4 - t3) * 1000.0, 2),
                "recalibration": round((t5 - t4) * 1000.0, 2),
                "total": round((t5 - t0) * 1000.0, 2),
            }

            self.latest_state = fused
            d = fused.to_dict()
            self.history.append(d)
            if len(self.history) > 300:
                self.history = self.history[-300:]
            return fused

    def get_metrics(self) -> Dict[str, Any]:
        with self.lock:
            eval_path = DATA_DIR / "evaluation_metrics.json"
            if not self.eval_metrics and eval_path.exists():
                with open(eval_path) as f:
                    self.eval_metrics = json.load(f)
            return {
                "evaluation": self.eval_metrics,
                "reliability_curve": self.calib_curve,
                "coverage_report": self.uncertainty.coverage_report(),
            }
