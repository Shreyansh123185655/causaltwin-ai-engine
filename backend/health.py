"""Layered Sensor Health Monitor with Cross-Modal Disagreement Detection.

Detects missingness, flatlines, out-of-range spikes, broadband/HF noise floods,
progressive CUSUM drift, and cross-modal lies/disagreement. Strictly rejects any
INFERRED values to prevent self-confirming feedback loops.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from .schema import (
    MODALITIES,
    MODALITY_FEATURES,
    ModalityReading,
    ModalityState,
    ModalityStatus,
    Provenance,
    ProvenanceViolationError,
)


class HealthMonitor:
    """Per-modality layered diagnostic monitor with rolling history."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = int(window_size)
        self.ref_mean: Dict[str, np.ndarray] = {}
        self.ref_std: Dict[str, np.ndarray] = {}
        self.ref_diff_std: Dict[str, np.ndarray] = {}
        self.ref_q05: Dict[str, np.ndarray] = {}
        self.ref_q95: Dict[str, np.ndarray] = {}
        self._fitted = False
        self.reset()

    def reset(self) -> None:
        """Clear rolling buffers and CUSUM accumulators."""
        self.windows: Dict[str, Deque[np.ndarray]] = {
            m: deque(maxlen=self.window_size) for m in MODALITIES
        }
        self.cusum_pos: Dict[str, np.ndarray] = {
            m: np.zeros(len(MODALITY_FEATURES[m]), dtype=np.float32) for m in MODALITIES
        }
        self.cusum_neg: Dict[str, np.ndarray] = {
            m: np.zeros(len(MODALITY_FEATURES[m]), dtype=np.float32) for m in MODALITIES
        }
        self.last_cross_residuals: Dict[str, float] = {m: 0.0 for m in MODALITIES}

    def fit_reference(self, df_clean: pd.DataFrame) -> None:
        """Fit baseline reference statistics from healthy training telemetry."""
        for mod in MODALITIES:
            cols = MODALITY_FEATURES[mod]
            mat = df_clean[cols].to_numpy(dtype=np.float32)
            # Filter out any non-finite rows if present
            finite_mask = np.isfinite(mat).all(axis=1)
            mat = mat[finite_mask]
            mean = mat.mean(axis=0)
            std = np.maximum(mat.std(axis=0), 1e-3)
            diffs = np.diff(mat, axis=0)
            diff_std = np.maximum(diffs.std(axis=0), 1e-3)
            self.ref_mean[mod] = mean.astype(np.float32)
            self.ref_std[mod] = std.astype(np.float32)
            self.ref_diff_std[mod] = diff_std.astype(np.float32)
            self.ref_q05[mod] = np.quantile(mat, 0.02, axis=0).astype(np.float32)
            self.ref_q95[mod] = np.quantile(mat, 0.98, axis=0).astype(np.float32)
        self._fitted = True

    def _ensure_fitted(self, mod: str, dim: int) -> None:
        if not self._fitted:
            self.ref_mean[mod] = np.zeros(dim, dtype=np.float32)
            self.ref_std[mod] = np.ones(dim, dtype=np.float32)
            self.ref_diff_std[mod] = np.ones(dim, dtype=np.float32)

    def cross_modal_residual(
        self,
        name: str,
        predicted: np.ndarray,
        actual: np.ndarray,
    ) -> float:
        """Compute standardized cross-modal disagreement residual in sigma units."""
        self._ensure_fitted(name, len(actual))
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            return 5.0
        z_diff = (actual - predicted) / self.ref_std[name]
        residual = float(np.sqrt(np.mean(z_diff ** 2)))
        self.last_cross_residuals[name] = residual
        return residual

    def assess(
        self,
        reading: ModalityReading,
        cross_modal_pred: Optional[np.ndarray] = None,
    ) -> ModalityStatus:
        """Run layered health checks on a single ModalityReading."""
        if reading.provenance == Provenance.INFERRED:
            raise ProvenanceViolationError(
                f"ProvenanceGuard blocked INFERRED data from entering HealthMonitor for '{reading.name}'."
            )

        mod = reading.name
        x = np.asarray(reading.features, dtype=np.float32)
        self._ensure_fitted(mod, len(x))

        severities: Dict[str, float] = {
            "presence": 0.0,
            "flatline": 0.0,
            "out_of_range": 0.0,
            "noise": 0.0,
            "drift": 0.0,
            "cross_modal": 0.0,
        }
        reasons = []

        # 1. Presence check
        if x.size == 0 or not np.isfinite(x).all():
            severities["presence"] = 1.0
            self.last_cross_residuals[mod] = 5.0
            return ModalityStatus(
                name=mod,
                state=ModalityState.MISSING,
                reliability=0.0,
                reason=f"{mod.capitalize()}: packet dropout / NaN values",
                severities=severities,
            )

        self.windows[mod].append(x.copy())
        hist = np.stack(list(self.windows[mod]), axis=0)

        # 2. Flatline check (near-zero rolling variance over recent steps)
        if len(hist) >= 5:
            recent = hist[-min(len(hist), 8):]
            norm_std = recent.std(axis=0) / self.ref_std[mod]
            max_norm_std = float(np.max(norm_std))
            if max_norm_std < 0.015:
                sev = float(np.clip(1.0 - max_norm_std / 0.015, 0.55, 1.0))
                severities["flatline"] = sev
                reasons.append(f"flatline signal (std={max_norm_std:.4f}σ)")

        # 3. Out-of-range check (standardized z-score against clean baseline)
        z = np.abs(x - self.ref_mean[mod]) / self.ref_std[mod]
        max_z = float(np.max(z))
        if max_z > 3.6:
            sev = float(np.clip((max_z - 3.6) / 2.8, 0.0, 1.0))
            severities["out_of_range"] = sev
            if sev > 0.35:
                reasons.append(f"out-of-range ({max_z:.1f}σ)")

        # 4. High-frequency noise / SNR collapse check
        if len(hist) >= 5:
            recent = hist[-min(len(hist), 8):]
            step_diffs = np.diff(recent, axis=0)
            hf_ratio = float(np.mean(np.abs(step_diffs) / self.ref_diff_std[mod]))
            if hf_ratio > 2.6:
                sev = float(np.clip((hf_ratio - 2.6) / 3.0, 0.0, 1.0))
                severities["noise"] = sev
                if sev > 0.35:
                    reasons.append(f"noise flood ({hf_ratio:.1f}x baseline jitter)")

        # 5. Two-sided CUSUM drift check (preferably on cross-modal residual!)
        if cross_modal_pred is not None and np.isfinite(cross_modal_pred).all():
            signed_z = (x - cross_modal_pred) / self.ref_std[mod]
            k_allow = 0.75
            h_thresh = 5.0
        else:
            signed_z = (x - self.ref_mean[mod]) / self.ref_std[mod]
            # Generous allowance without cross-modal pred so valid heavy_load doesn't false alarm
            k_allow = 2.0
            h_thresh = 10.0

        self.cusum_pos[mod] = np.maximum(0.0, self.cusum_pos[mod] + signed_z - k_allow)
        self.cusum_neg[mod] = np.maximum(0.0, self.cusum_neg[mod] - signed_z - k_allow)
        max_cusum = float(max(np.max(self.cusum_pos[mod]), np.max(self.cusum_neg[mod])))
        if max_cusum > h_thresh:
            sev = float(np.clip((max_cusum - h_thresh) / (h_thresh * 1.2), 0.0, 1.0))
            severities["drift"] = sev
            if sev > 0.35:
                reasons.append(f"progressive drift (CUSUM={max_cusum:.1f})")

        # 6. Cross-modal disagreement check (catches stuck / adversarial lies)
        if cross_modal_pred is not None and np.isfinite(cross_modal_pred).all():
            cm_res = self.cross_modal_residual(mod, cross_modal_pred, x)
            if cm_res > 2.2:
                sev = float(np.clip((cm_res - 2.2) / 1.6, 0.0, 1.0))
                severities["cross_modal"] = sev
                if sev > 0.35:
                    reasons.append(f"cross-modal mismatch ({cm_res:.2f}σ)")

        max_sev = float(max(severities.values()))
        if max_sev > 0.4:
            state = ModalityState.DEGRADED
            reason = f"{mod.capitalize()}: " + ", ".join(reasons) if reasons else f"{mod.capitalize()}: degraded"
        else:
            state = ModalityState.OK
            reason = f"{mod.capitalize()}: nominal"

        raw_rel = float(np.clip(1.0 - max_sev, 0.0, 1.0))
        return ModalityStatus(
            name=mod,
            state=state,
            reliability=raw_rel,
            reason=reason,
            severities=severities,
        )
