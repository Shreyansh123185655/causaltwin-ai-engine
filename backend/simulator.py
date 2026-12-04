"""Multimodal Smart Factory Simulator with Cross-Modal Physics & Failure Injection.

Simulates a motor + conveyor assembly with 5 hidden operational states:
    idle, normal_load, heavy_load, fault_bearing, jam

Four sensor modalities are generated from shared latent physical processes
(speed, load torque, bearing impulse, jam strain, thermal inertia) plus
sensor-specific noise so each modality is partially informative and partially
redundant—enabling cross-modal reconstruction while ensuring no single sensor
is trivially sufficient on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .schema import (
    MACHINE_STATES,
    MODALITIES,
    MODALITY_FEATURES,
    ModalityReading,
    ModalityState,
    Provenance,
)


FAILURE_MODES = (
    "dropout",
    "flatline",
    "noise_flood",
    "drift",
    "stuck",
    "adversarial_lie",
)

# Realistic transition probabilities once dwell timer expires
TRANSITION_MATRIX: Dict[str, Dict[str, float]] = {
    "idle": {"normal_load": 0.72, "heavy_load": 0.14, "fault_bearing": 0.08, "jam": 0.06},
    "normal_load": {"heavy_load": 0.44, "idle": 0.28, "fault_bearing": 0.18, "jam": 0.10},
    "heavy_load": {"normal_load": 0.34, "jam": 0.30, "fault_bearing": 0.26, "idle": 0.10},
    "fault_bearing": {"heavy_load": 0.25, "jam": 0.32, "normal_load": 0.20, "idle": 0.23},
    "jam": {"idle": 0.60, "normal_load": 0.22, "fault_bearing": 0.18},
}

# Approximate reference scales used for realistic failure magnitudes
FEATURE_SCALES: Dict[str, float] = {
    "motion_energy": 0.30,
    "brightness": 0.10,
    "object_present": 0.45,
    "blur": 0.15,
    "rms": 0.25,
    "spectral_centroid": 350.0,
    "band_low": 0.25,
    "band_high": 0.25,
    "accel_rms": 1.20,
    "dom_freq": 28.0,
    "kurtosis": 2.20,
    "crest_factor": 1.40,
    "temp_c": 6.00,
}


@dataclass
class FailureSpec:
    """Scheduled or active sensor corruption episode."""

    modality: str
    mode: str
    start: int
    duration: int
    severity: float = 1.0

    @property
    def end(self) -> int:
        return self.start + self.duration

    def is_active(self, step: int) -> bool:
        return self.start <= step < self.end


class FactorySim:
    """Seedable multimodal factory simulator for both batch generation and live streaming."""

    def __init__(self, seed: int = 42, dt_seconds: float = 0.2) -> None:
        self.seed = seed
        self.dt_seconds = dt_seconds
        self.rng = np.random.default_rng(seed)
        self._failures: List[FailureSpec] = []
        self._reset_dynamics()

    def _reset_dynamics(self) -> None:
        self.step_idx = 0
        self.current_state = "normal_load"
        self.dwell_remaining = int(self.rng.integers(20, 61))
        self.temp_state = 42.0
        self.last_clean: Dict[str, np.ndarray] = {}
        self.last_observed: Dict[str, np.ndarray] = {}
        self._flatline_cache: Dict[str, np.ndarray] = {}

    def reset(self, seed: Optional[int] = None, keep_failures: bool = False) -> None:
        """Reset simulation state and optionally re-seed."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        if not keep_failures:
            self._failures.clear()
        self._reset_dynamics()

    def inject_failure(
        self,
        modality: str,
        mode: str,
        start: int,
        duration: int,
        severity: float = 1.0,
    ) -> FailureSpec:
        """Schedule a sensor failure injection on a modality."""
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality '{modality}'. Expected one of {MODALITIES}.")
        if mode not in FAILURE_MODES:
            raise ValueError(f"Unknown failure mode '{mode}'. Expected one of {FAILURE_MODES}.")
        if duration <= 0:
            raise ValueError("Failure duration must be positive.")
        spec = FailureSpec(
            modality=modality,
            mode=mode,
            start=int(start),
            duration=int(duration),
            severity=float(severity),
        )
        # Remove overlapping failure on same modality to keep schedule unambiguous
        self._failures = [
            f
            for f in self._failures
            if not (f.modality == modality and max(f.start, spec.start) < min(f.end, spec.end))
        ]
        self._failures.append(spec)
        return spec

    def clear_failure(self, modality: str, at_step: Optional[int] = None) -> None:
        """Immediately end any active or future failure for a modality."""
        cutoff = self.step_idx if at_step is None else at_step
        updated: List[FailureSpec] = []
        for f in self._failures:
            if f.modality != modality:
                updated.append(f)
            elif f.end <= cutoff:
                updated.append(f)
            elif f.start < cutoff:
                updated.append(
                    FailureSpec(
                        modality=f.modality,
                        mode=f.mode,
                        start=f.start,
                        duration=cutoff - f.start,
                        severity=f.severity,
                    )
                )
        self._failures = updated
        self._flatline_cache.pop(modality, None)

    def _next_hidden_state(self) -> str:
        self.dwell_remaining -= 1
        if self.dwell_remaining <= 0:
            choices = list(TRANSITION_MATRIX[self.current_state].keys())
            probs = list(TRANSITION_MATRIX[self.current_state].values())
            self.current_state = str(self.rng.choice(choices, p=probs))
            self.dwell_remaining = int(self.rng.integers(20, 61))
        return self.current_state

    def _sample_clean_modalities(self, state: str) -> Dict[str, np.ndarray]:
        """Generate clean sensor vectors coupled via shared latent physics."""
        # Shared latent drivers with deliberate overlap across states:
        #   speed, load, bearing_impulse, jam_strain
        if state == "idle":
            speed = float(np.clip(self.rng.normal(0.08, 0.06), 0.0, 1.0))
            load = float(np.clip(self.rng.normal(0.10, 0.08), 0.0, 1.2))
            impulse = float(np.clip(self.rng.normal(0.12, 0.08), 0.0, 1.5))
            strain = float(np.clip(self.rng.normal(0.05, 0.04), 0.0, 1.0))
            obj_prob = 0.18
            target_temp = 35.0
        elif state == "normal_load":
            speed = float(np.clip(self.rng.normal(0.62, 0.11), 0.15, 1.1))
            load = float(np.clip(self.rng.normal(0.48, 0.12), 0.1, 1.1))
            impulse = float(np.clip(self.rng.normal(0.24, 0.11), 0.0, 1.5))
            strain = float(np.clip(self.rng.normal(0.12, 0.06), 0.0, 1.0))
            obj_prob = 0.78
            target_temp = 47.0
        elif state == "heavy_load":
            speed = float(np.clip(self.rng.normal(0.76, 0.12), 0.25, 1.2))
            load = float(np.clip(self.rng.normal(0.84, 0.13), 0.35, 1.3))
            impulse = float(np.clip(self.rng.normal(0.36, 0.13), 0.05, 1.5))
            strain = float(np.clip(self.rng.normal(0.28, 0.10), 0.0, 1.0))
            obj_prob = 0.92
            target_temp = 61.0
        elif state == "fault_bearing":
            # Mechanically similar speed/load to normal_load on camera,
            # but elevated high-frequency impulse & acoustic whine.
            speed = float(np.clip(self.rng.normal(0.58, 0.13), 0.15, 1.1))
            load = float(np.clip(self.rng.normal(0.54, 0.15), 0.1, 1.2))
            impulse = float(np.clip(self.rng.normal(0.88, 0.16), 0.35, 1.6))
            strain = float(np.clip(self.rng.normal(0.30, 0.11), 0.0, 1.0))
            obj_prob = 0.74
            target_temp = 58.0
        else:  # jam
            # Belt stops moving (low camera motion) while object remains stuck
            # and motor strains (low-freq hum + torque vibration + rising heat).
            speed = float(np.clip(self.rng.normal(0.09, 0.07), 0.0, 0.45))
            load = float(np.clip(self.rng.normal(0.78, 0.16), 0.3, 1.3))
            impulse = float(np.clip(self.rng.normal(0.45, 0.18), 0.05, 1.5))
            strain = float(np.clip(self.rng.normal(0.90, 0.14), 0.4, 1.4))
            obj_prob = 0.90
            target_temp = 68.0

        # Smooth thermal inertia (first-order lag)
        self.temp_state = 0.93 * self.temp_state + 0.07 * target_temp + float(self.rng.normal(0.0, 0.35))

        # 1. Camera: [motion_energy, brightness, object_present, blur]
        # Notice: camera cannot easily tell normal_load from fault_bearing!
        motion_energy = float(np.clip(0.85 * speed + 0.08 * impulse + self.rng.normal(0.0, 0.09), 0.0, 1.5))
        brightness = float(np.clip(0.68 - 0.05 * load + self.rng.normal(0.0, 0.07), 0.1, 1.0))
        object_present = float(
            np.clip(
                (1.0 if self.rng.random() < obj_prob else 0.0) * 0.85 + 0.15 * load + self.rng.normal(0.0, 0.12),
                0.0,
                1.2,
            )
        )
        blur = float(np.clip(0.12 + 0.35 * speed + 0.18 * strain + self.rng.normal(0.0, 0.08), 0.0, 1.2))
        cam_vec = np.array([motion_energy, brightness, object_present, blur], dtype=np.float32)

        # 2. Audio: [rms, spectral_centroid, band_low, band_high]
        # Audio hears total load/strain energy well, but confuses heavy_load vs jam without camera motion
        rms = float(np.clip(0.15 + 0.52 * load + 0.15 * speed + 0.22 * strain + self.rng.normal(0.0, 0.16), 0.02, 2.0))
        spectral_centroid = float(
            np.clip(400.0 + 520.0 * speed + 440.0 * impulse + 180.0 * strain + self.rng.normal(0.0, 240.0), 150.0, 2600.0)
        )
        band_low = float(np.clip(0.16 + 0.45 * load + 0.34 * strain + self.rng.normal(0.0, 0.18), 0.02, 2.0))
        band_high = float(np.clip(0.12 + 0.25 * speed + 0.48 * impulse + self.rng.normal(0.0, 0.19), 0.02, 2.0))
        aud_vec = np.array([rms, spectral_centroid, band_low, band_high], dtype=np.float32)

        # 3. Vibration: [accel_rms, dom_freq, kurtosis, crest_factor]
        # Vibration senses mechanical energy & bearing impacts, with overlap across heavy_load/fault_bearing/jam
        accel_rms = float(
            np.clip(0.38 + 2.1 * load + 1.4 * impulse + 1.5 * strain + self.rng.normal(0.0, 0.68), 0.05, 8.5)
        )
        dom_freq = float(np.clip(20.0 + 58.0 * speed + 30.0 * impulse + 15.0 * strain + self.rng.normal(0.0, 18.0), 5.0, 180.0))
        kurtosis = float(np.clip(2.6 + 3.8 * impulse + 2.4 * strain + self.rng.normal(0.0, 1.25), 1.5, 14.0))
        crest_factor = float(np.clip(1.9 + 2.2 * impulse + 2.0 * strain + self.rng.normal(0.0, 0.85), 1.0, 9.0))
        vib_vec = np.array([accel_rms, dom_freq, kurtosis, crest_factor], dtype=np.float32)

        # 4. Temperature: [temp_c]
        temp_vec = np.array([float(np.clip(self.temp_state, 20.0, 105.0))], dtype=np.float32)

        return {
            "camera": cam_vec,
            "audio": aud_vec,
            "vibration": vib_vec,
            "temperature": temp_vec,
        }

    def _apply_failure(
        self,
        modality: str,
        clean_vec: np.ndarray,
        spec: FailureSpec,
        step: int,
    ) -> Tuple[np.ndarray, str]:
        """Apply specified failure mode and return (corrupted_vector, ground_truth_health)."""
        feat_names = MODALITY_FEATURES[modality]
        scales = np.array([FEATURE_SCALES[f] for f in feat_names], dtype=np.float32)
        elapsed = step - spec.start
        progress = float(elapsed) / max(1, spec.duration)

        if spec.mode == "dropout":
            return np.full_like(clean_vec, np.nan, dtype=np.float32), ModalityState.MISSING.value

        if spec.mode == "flatline":
            if modality not in self._flatline_cache:
                base = self.last_clean.get(modality, clean_vec).copy()
                self._flatline_cache[modality] = base
            return self._flatline_cache[modality].copy(), ModalityState.DEGRADED.value

        if spec.mode == "noise_flood":
            # Large high-frequency + broadband noise spike causing SNR collapse
            polarity = 1.0 if (step % 2 == 0) else -1.0
            jitter = self.rng.normal(0.0, 3.8 * spec.severity, size=clean_vec.shape).astype(np.float32)
            hf_burst = polarity * 2.2 * spec.severity
            corrupted = clean_vec + (jitter + hf_burst) * scales
            return corrupted.astype(np.float32), ModalityState.DEGRADED.value

        if spec.mode == "drift":
            # Smooth progressive bias exceeding CUSUM thresholds quickly
            direction = 1.0 if modality != "camera" else -1.0
            ramp = (0.8 + 4.2 * progress) * spec.severity * direction
            corrupted = clean_vec + ramp * scales
            return corrupted.astype(np.float32), ModalityState.DEGRADED.value

        if spec.mode == "stuck":
            # Stuck at an implausible out-of-range constant
            stuck_val = clean_vec * 0.0 - 2.5 * scales
            if modality == "temperature":
                stuck_val = np.array([15.0], dtype=np.float32)
            elif modality == "camera":
                stuck_val = np.array([0.0, 0.02, 0.0, 0.95], dtype=np.float32)
            return stuck_val.astype(np.float32), ModalityState.DEGRADED.value

        if spec.mode == "adversarial_lie":
            # Plausible readings from a contradicting state ("idle" when active, or "heavy_load" when idle)
            fake_state = "idle" if self.current_state != "idle" else "heavy_load"
            old_temp = self.temp_state
            fake_clean = self._sample_clean_modalities(fake_state)[modality]
            self.temp_state = old_temp
            return fake_clean.astype(np.float32), ModalityState.DEGRADED.value

        return clean_vec, ModalityState.OK.value

    def step_live(self, force_state: Optional[str] = None) -> Dict[str, object]:
        """Advance simulation by one tick and return readings + ground truth."""
        state = force_state if force_state in MACHINE_STATES else self._next_hidden_state()
        clean_map = self._sample_clean_modalities(state)
        observed_map: Dict[str, np.ndarray] = {}
        health_map: Dict[str, str] = {}
        ts = self.step_idx * self.dt_seconds

        for mod in MODALITIES:
            active = next(
                (f for f in self._failures if f.modality == mod and f.is_active(self.step_idx)),
                None,
            )
            if active is None:
                self._flatline_cache.pop(mod, None)
                observed_map[mod] = clean_map[mod].copy()
                health_map[mod] = ModalityState.OK.value
                self.last_clean[mod] = clean_map[mod].copy()
            else:
                corrupted, gt_health = self._apply_failure(mod, clean_map[mod], active, self.step_idx)
                observed_map[mod] = corrupted
                health_map[mod] = gt_health

        readings = {
            mod: ModalityReading(
                name=mod,
                features=observed_map[mod],
                timestamp=ts,
                status=ModalityState(health_map[mod]),
                provenance=Provenance.OBSERVED,
            )
            for mod in MODALITIES
        }

        payload = {
            "step": self.step_idx,
            "timestamp": ts,
            "true_state": state,
            "clean_features": clean_map,
            "observed_features": observed_map,
            "readings": readings,
            "health_flags": health_map,
        }
        self.step_idx += 1
        return payload

    def generate(self, n_steps: int = 6000) -> pd.DataFrame:
        """Generate a full tabular dataset with observed, clean, and health columns."""
        rows: List[Dict[str, object]] = []
        for _ in range(n_steps):
            tick = self.step_live()
            row: Dict[str, object] = {
                "step": tick["step"],
                "timestamp": tick["timestamp"],
                "true_state": tick["true_state"],
            }
            for mod in MODALITIES:
                feat_names = MODALITY_FEATURES[mod]
                obs_vec = tick["observed_features"][mod]
                clean_vec = tick["clean_features"][mod]
                for idx, fname in enumerate(feat_names):
                    row[fname] = float(obs_vec[idx])
                    row[f"clean_{fname}"] = float(clean_vec[idx])
                row[f"health_{mod}"] = tick["health_flags"][mod]
            rows.append(row)
        return pd.DataFrame(rows)
