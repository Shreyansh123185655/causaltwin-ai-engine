"""Continuous Reliability Estimation with EWMA, Hysteresis, and Isotonic Calibration.

Translates discrete/continuous health diagnostics and cross-modal disagreement into
smooth trust weights in [0, 1] calibrated against empirical signal usefulness.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .schema import MODALITIES, MODALITY_FEATURES, ModalityState, ModalityStatus


class ReliabilityEstimator:
    """Maintains calibrated, smoothed per-modality trust scores with hysteresis."""

    def __init__(self, alpha: float = 0.3, hysteresis_steps: int = 10) -> None:
        self.alpha = float(alpha)
        self.hysteresis_steps = int(hysteresis_steps)
        self.calibrator: Optional[IsotonicRegression] = None
        self.calib_raw: List[float] = []
        self.calib_emp: List[float] = []
        self.reset()

    def reset(self) -> None:
        """Reset smoothed reliabilities and hysteresis counters."""
        self.ewma_rel: Dict[str, float] = {m: 1.0 for m in MODALITIES}
        self.healthy_streak: Dict[str, int] = {m: self.hysteresis_steps for m in MODALITIES}
        self.trusted: Dict[str, bool] = {m: True for m in MODALITIES}

    def _compute_raw_reliability(self, status: ModalityStatus, cross_modal_res: float) -> float:
        if status.state == ModalityState.MISSING:
            return 0.0
        max_sev = max(status.severities.values()) if status.severities else (1.0 - status.reliability)
        rule_rel = float(np.clip(1.0 - max_sev, 0.0, 1.0))
        # Continuous cross-modal consistency term (1.0 near 0 sigma, decays smoothly past 1.8 sigma)
        cm_penalty = float(np.clip((cross_modal_res - 1.8) / 3.5, 0.0, 0.85))
        cm_rel = 1.0 - cm_penalty
        raw = min(rule_rel, 0.65 * rule_rel + 0.35 * cm_rel)
        if self.calibrator is not None:
            raw = float(np.clip(self.calibrator.predict([raw])[0], 0.0, 1.0))
        return float(np.clip(raw, 0.0, 1.0))

    def update(
        self,
        statuses: Dict[str, ModalityStatus],
        cross_modal_residuals: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Update per-modality reliabilities with EWMA smoothing and recovery hysteresis."""
        cross_modal_residuals = cross_modal_residuals or {}
        out: Dict[str, float] = {}

        for mod in MODALITIES:
            status = statuses.get(mod)
            if status is None:
                out[mod] = 0.0
                continue

            cm_res = float(cross_modal_residuals.get(mod, 0.0))
            raw = self._compute_raw_reliability(status, cm_res)

            if status.state == ModalityState.MISSING:
                # Immediate trust drop on hard dropout
                self.ewma_rel[mod] = 0.0
                self.healthy_streak[mod] = 0
                self.trusted[mod] = False
            else:
                self.ewma_rel[mod] = (
                    self.alpha * raw + (1.0 - self.alpha) * self.ewma_rel[mod]
                )
                if status.state == ModalityState.OK and raw >= 0.7:
                    self.healthy_streak[mod] += 1
                    if self.healthy_streak[mod] >= self.hysteresis_steps:
                        self.trusted[mod] = True
                else:
                    self.healthy_streak[mod] = 0
                    if status.state == ModalityState.DEGRADED:
                        self.trusted[mod] = False

                # While untrusted (recovering), cap trust below full until hysteresis clears
                if not self.trusted[mod]:
                    cap = 0.25 + 0.55 * (self.healthy_streak[mod] / max(1, self.hysteresis_steps))
                    self.ewma_rel[mod] = min(self.ewma_rel[mod], cap)

            rel_val = float(np.clip(self.ewma_rel[mod], 0.0, 1.0))
            status.reliability = rel_val
            if not self.trusted[mod] and status.state == ModalityState.OK:
                status.on_probation = True
                status.probation_progress = float(self.healthy_streak[mod] / max(1, self.hysteresis_steps))
            else:
                status.on_probation = False
                status.probation_progress = 1.0 if self.trusted[mod] else 0.0
            out[mod] = rel_val

        return out

    def fit_calibration(
        self,
        df_with_failures: pd.DataFrame,
        health_monitor: object,
    ) -> Dict[str, List[float]]:
        """Fit isotonic regression mapping raw reliability -> empirical signal usefulness."""
        from .schema import ModalityReading, Provenance

        raw_scores: List[float] = []
        empirical_usefulness: List[float] = []

        # Compute clean feature stds for normalized corruption error
        clean_stds: Dict[str, np.ndarray] = {}
        for mod in MODALITIES:
            clean_cols = [f"clean_{c}" for c in MODALITY_FEATURES[mod]]
            clean_stds[mod] = np.maximum(df_with_failures[clean_cols].to_numpy(dtype=np.float32).std(axis=0), 1e-3)

        health_monitor.reset()
        for _, row in df_with_failures.iterrows():
            for mod in MODALITIES:
                obs = np.array([row[c] for c in MODALITY_FEATURES[mod]], dtype=np.float32)
                clean = np.array([row[f"clean_{c}"] for c in MODALITY_FEATURES[mod]], dtype=np.float32)
                reading = ModalityReading(name=mod, features=obs, timestamp=float(row["timestamp"]), provenance=Provenance.OBSERVED)
                status = health_monitor.assess(reading)
                if status.state == ModalityState.MISSING:
                    raw = 0.0
                    usefulness = 0.0
                else:
                    max_sev = max(status.severities.values())
                    raw = float(np.clip(1.0 - max_sev, 0.0, 1.0))
                    norm_err = float(np.sqrt(np.mean(((obs - clean) / clean_stds[mod]) ** 2)))
                    usefulness = float(1.0 / (1.0 + norm_err))
                raw_scores.append(raw)
                empirical_usefulness.append(usefulness)

        raw_arr = np.asarray(raw_scores, dtype=np.float64)
        emp_arr = np.asarray(empirical_usefulness, dtype=np.float64)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_arr, emp_arr)
        self.calibrator = iso
        self.calib_raw = raw_arr.tolist()
        self.calib_emp = emp_arr.tolist()
        return self.reliability_curve()

    def reliability_curve(self, n_bins: int = 10) -> Dict[str, List[float]]:
        """Return binned reliability vs empirical usefulness data for calibration plots."""
        if not self.calib_raw:
            xs = np.linspace(0.05, 0.95, n_bins).tolist()
            return {"bin_centers": xs, "mean_predicted": xs, "mean_empirical": xs, "counts": [0] * n_bins}

        raw = np.asarray(self.calib_raw)
        pred = self.calibrator.predict(raw) if self.calibrator is not None else raw
        emp = np.asarray(self.calib_emp)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        centers, mean_pred, mean_emp, counts = [], [], [], []
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            mask = (pred >= lo) & (pred <= hi if i == n_bins - 1 else pred < hi)
            if mask.any():
                centers.append(float(0.5 * (lo + hi)))
                mean_pred.append(float(pred[mask].mean()))
                mean_emp.append(float(emp[mask].mean()))
                counts.append(int(mask.sum()))
        return {
            "bin_centers": centers,
            "mean_predicted": mean_pred,
            "mean_empirical": mean_emp,
            "counts": counts,
        }
