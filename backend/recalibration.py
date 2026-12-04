"""Sensor Return Recalibration, Reconstruction Self-Audit, and Verified Replay Buffer.

Detects MISSING/DEGRADED -> OK transitions and executes:
    1. Probation ramp over N steps (accelerated when incoming observations match prior inference)
    2. Reconstruction audit comparing inferred predictions vs ground truth / overlap readings
    3. Drift bias estimation (median residual over 15-step overlap) + compensating offset
    4. Smooth 5-step visual handoff blend
    5. Verified OBSERVED-only replay buffer (enforced by ProvenanceGuard) + optional decoder fine-tune
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from .fusion import ProvenanceGuard, SenseFusionNet, gaussian_nll
from .schema import (
    MODALITIES,
    MODALITY_FEATURES,
    ModalityState,
    ModalityStatus,
    Provenance,
    TaggedValue,
)


@dataclass
class OutageTracker:
    active: bool = False
    start_step: Optional[int] = None
    inferred_means: List[np.ndarray] = None
    inferred_lowers: List[np.ndarray] = None
    inferred_uppers: List[np.ndarray] = None
    clean_truths: List[np.ndarray] = None
    last_inferred_mean: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.inferred_means = []
        self.inferred_lowers = []
        self.inferred_uppers = []
        self.clean_truths = []


class RecalibrationManager:
    """Manages sensor recovery probation, reconstruction audits, drift offsets, and replay."""

    def __init__(
        self,
        probation_steps: int = 10,
        overlap_steps: int = 15,
        handoff_steps: int = 5,
        replay_capacity: int = 400,
    ) -> None:
        self.probation_steps = int(probation_steps)
        self.overlap_steps = int(overlap_steps)
        self.handoff_steps = int(handoff_steps)
        self.replay_capacity = int(replay_capacity)
        self.reset()

    def reset(self) -> None:
        self.prev_states: Dict[str, ModalityState] = {m: ModalityState.OK for m in MODALITIES}
        self.outages: Dict[str, OutageTracker] = {m: OutageTracker() for m in MODALITIES}
        self.probation_step: Dict[str, int] = {m: self.probation_steps for m in MODALITIES}
        self.in_probation: Dict[str, bool] = {m: False for m in MODALITIES}
        self.overlap_residuals: Dict[str, Deque[np.ndarray]] = {
            m: deque(maxlen=self.overlap_steps) for m in MODALITIES
        }
        self.handoff_counter: Dict[str, int] = {m: self.handoff_steps for m in MODALITIES}
        self.bias_offsets: Dict[str, np.ndarray] = {
            m: np.zeros(len(MODALITY_FEATURES[m]), dtype=np.float32) for m in MODALITIES
        }
        self.audits: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.replay_buffer: Dict[str, Deque[Tuple[Dict[str, np.ndarray], np.ndarray]]] = {
            m: deque(maxlen=self.replay_capacity) for m in MODALITIES
        }

    def apply_bias_offset(self, modality: str, raw_vec: np.ndarray) -> np.ndarray:
        """Apply learned post-recovery bias offset if finite."""
        if not np.isfinite(raw_vec).all():
            return raw_vec
        return (raw_vec - self.bias_offsets[modality]).astype(np.float32)

    def record_outage_step(
        self,
        modality: str,
        step: int,
        inferred_mean: np.ndarray,
        inferred_lower: np.ndarray,
        inferred_upper: np.ndarray,
        clean_truth: Optional[np.ndarray] = None,
    ) -> None:
        """Record AI-inferred trace during an outage so it can be audited upon return."""
        tr = self.outages[modality]
        if not tr.active:
            tr.active = True
            tr.start_step = step
            tr.inferred_means.clear()
            tr.inferred_lowers.clear()
            tr.inferred_uppers.clear()
            tr.clean_truths.clear()
        tr.inferred_means.append(inferred_mean.copy())
        tr.inferred_lowers.append(inferred_lower.copy())
        tr.inferred_uppers.append(inferred_upper.copy())
        tr.last_inferred_mean = inferred_mean.copy()
        if clean_truth is not None and np.isfinite(clean_truth).all():
            tr.clean_truths.append(clean_truth.copy())

    def step(
        self,
        step_idx: int,
        timestamp: float,
        statuses: Dict[str, ModalityStatus],
        observed_map: Dict[str, np.ndarray],
        cross_modal_preds: Dict[str, np.ndarray],
        inferred_bounds: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        ref_stds: Optional[Dict[str, np.ndarray]] = None,
        clean_map: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Tuple[np.ndarray, float]]:
        """Process one tick of recovery transitions, probation, audits, and smooth handoffs.

        Returns optional handoff blend overrides {mod: (last_inferred_mean, obs_weight)}.
        """
        blend_overrides: Dict[str, Tuple[np.ndarray, float]] = {}

        for mod in MODALITIES:
            cur_state = statuses[mod].state
            prev_state = self.prev_states[mod]
            obs = observed_map[mod]
            inf_mean, inf_low, inf_high = inferred_bounds[mod]

            if cur_state != ModalityState.OK:
                if prev_state == ModalityState.OK:
                    self.events.append(
                        {
                            "step": step_idx,
                            "timestamp": timestamp,
                            "modality": mod,
                            "type": "FAILURE_DETECTED",
                            "message": statuses[mod].reason,
                        }
                    )
                clean_truth = clean_map[mod] if clean_map is not None else None
                self.record_outage_step(mod, step_idx, inf_mean, inf_low, inf_high, clean_truth=clean_truth)
                self.in_probation[mod] = False
                self.probation_step[mod] = 0
                self.handoff_counter[mod] = 0
                self.prev_states[mod] = cur_state
                continue

            # Transition: MISSING/DEGRADED -> OK
            if prev_state != ModalityState.OK and cur_state == ModalityState.OK:
                self.in_probation[mod] = True
                self.probation_step[mod] = 1
                self.handoff_counter[mod] = 1
                self.overlap_residuals[mod].clear()
                self.events.append(
                    {
                        "step": step_idx,
                        "timestamp": timestamp,
                        "modality": mod,
                        "type": "SENSOR_RETURNED",
                        "message": f"{mod.capitalize()} returned; entering {self.probation_steps}-step probation.",
                    }
                )
                self._finalize_outage_audit(mod, step_idx, timestamp, obs, inf_mean, inf_low, inf_high, ref_stds)

            # Active probation ramp (accelerated if observation agrees with 95% interval)
            if self.in_probation[mod]:
                agrees = bool(np.all((obs >= inf_low) & (obs <= inf_high)))
                increment = 2 if agrees else 1
                self.probation_step[mod] = min(self.probation_steps, self.probation_step[mod] + increment)
                progress = self.probation_step[mod] / max(1, self.probation_steps)

                # Blend observed and prior reliability smoothly during probation
                statuses[mod].on_probation = True
                statuses[mod].probation_progress = float(progress)
                statuses[mod].reliability = float(min(statuses[mod].reliability, 0.25 + 0.75 * progress))

                # Overlap residual collection for bias/drift offset estimation
                cm_pred = cross_modal_preds.get(mod, inf_mean)
                if np.isfinite(obs).all() and np.isfinite(cm_pred).all():
                    self.overlap_residuals[mod].append(obs - cm_pred)

                if len(self.overlap_residuals[mod]) >= min(self.overlap_steps, 8):
                    med_res = np.median(np.stack(list(self.overlap_residuals[mod]), axis=0), axis=0)
                    std_vec = ref_stds[mod] if ref_stds and mod in ref_stds else np.ones_like(med_res)
                    if float(np.max(np.abs(med_res) / std_vec)) > 1.35:
                        self.bias_offsets[mod] = (self.bias_offsets[mod] + 0.5 * med_res).astype(np.float32)
                        self.events.append(
                            {
                                "step": step_idx,
                                "timestamp": timestamp,
                                "modality": mod,
                                "type": "BIAS_COMPENSATED",
                                "message": f"{mod.capitalize()} return residual corrected via 15-step median offset.",
                            }
                        )

                if self.probation_step[mod] >= self.probation_steps:
                    self.in_probation[mod] = False
                    statuses[mod].on_probation = False
                    statuses[mod].probation_progress = 1.0
                    self.events.append(
                        {
                            "step": step_idx,
                            "timestamp": timestamp,
                            "modality": mod,
                            "type": "PROBATION_CLEARED",
                            "message": f"{mod.capitalize()} cleared probation and restored to full trust.",
                        }
                    )

            # Smooth 5-step visual handoff blend
            if self.handoff_counter[mod] < self.handoff_steps and self.outages[mod].last_inferred_mean is not None:
                alpha_obs = float(self.handoff_counter[mod] / max(1, self.handoff_steps))
                blend_overrides[mod] = (self.outages[mod].last_inferred_mean, alpha_obs)
                self.handoff_counter[mod] += 1

            self.prev_states[mod] = cur_state

        return blend_overrides

    def _finalize_outage_audit(
        self,
        mod: str,
        end_step: int,
        timestamp: float,
        returning_obs: np.ndarray,
        inf_mean: np.ndarray,
        inf_low: np.ndarray,
        inf_high: np.ndarray,
        ref_stds: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        tr = self.outages[mod]
        if not tr.active or not tr.inferred_means:
            return

        feat_names = MODALITY_FEATURES[mod]
        preds = np.stack(tr.inferred_means, axis=0)
        lows = np.stack(tr.inferred_lowers, axis=0)
        highs = np.stack(tr.inferred_uppers, axis=0)
        std_vec = ref_stds[mod] if ref_stds and mod in ref_stds else np.ones(len(feat_names), dtype=np.float32)

        if tr.clean_truths and len(tr.clean_truths) == len(preds):
            truths = np.stack(tr.clean_truths, axis=0)
            audit_mode = "outage_ground_truth"
        else:
            # Sensor-blind fallback: compare boundary prediction at return instant
            preds = inf_mean[None, :]
            lows = inf_low[None, :]
            highs = inf_high[None, :]
            truths = returning_obs[None, :]
            audit_mode = "return_boundary_check"

        sq_err_norm = ((preds - truths) / std_vec) ** 2
        rmse = float(np.sqrt(np.mean(sq_err_norm)))
        per_feat_rmse = np.sqrt(np.mean(sq_err_norm, axis=0))
        worst_idx = int(np.argmax(per_feat_rmse))
        coverage = float(np.mean((truths >= lows) & (truths <= highs)))

        audit = {
            "modality": mod,
            "outage_start": int(tr.start_step or 0),
            "outage_end": int(end_step),
            "steps_inferred": int(len(tr.inferred_means)),
            "rmse": rmse,
            "interval_coverage": coverage,
            "worst_feature": feat_names[worst_idx],
            "audit_mode": audit_mode,
            "timestamp": float(timestamp),
        }
        self.audits.append(audit)
        self.events.append(
            {
                "step": end_step,
                "timestamp": timestamp,
                "modality": mod,
                "type": "RECONSTRUCTION_AUDIT",
                "message": (
                    f"{mod.capitalize()} audit: {audit['steps_inferred']} steps inferred, "
                    f"RMSE={rmse:.2f}σ, {coverage:.0%} within 95% band (worst: {audit['worst_feature']})."
                ),
            }
        )
        tr.active = False

    def push_verified_observation(
        self,
        modality: str,
        tagged_obs: TaggedValue,
        context_inputs: Dict[str, np.ndarray],
    ) -> None:
        """Append verified OBSERVED sample to replay buffer; raises on INFERRED data."""
        ProvenanceGuard.assert_observed(tagged_obs, context=f"recalibration_replay_buffer[{modality}]")
        vec = np.asarray(tagged_obs.value, dtype=np.float32)
        if np.isfinite(vec).all():
            ctx_copy = {m: np.array(v, dtype=np.float32, copy=True) for m, v in context_inputs.items()}
            self.replay_buffer[modality].append((ctx_copy, vec))

    def online_update(
        self,
        model: SenseFusionNet,
        modality: str,
        steps: int = 50,
        lr: float = 1e-3,
        device: torch.device = torch.device("cpu"),
    ) -> Optional[float]:
        """Fine-tune ONLY the affected modality decoder on verified OBSERVED replay samples."""
        buf = list(self.replay_buffer[modality])
        if len(buf) < 8:
            return None

        # Freeze all parameters except decoders[modality]
        for p in model.parameters():
            p.requires_grad = False
        for p in model.decoders[modality].parameters():
            p.requires_grad = True

        optimizer = torch.optim.Adam(model.decoders[modality].parameters(), lr=lr)
        model.train()
        mod_idx = MODALITIES.index(modality)
        rng = np.random.default_rng(7)
        final_loss = 0.0

        for _ in range(steps):
            idx_batch = rng.choice(len(buf), size=min(16, len(buf)), replace=True)
            batch_ctx = {m: [] for m in MODALITIES}
            batch_targets = []
            for bi in idx_batch:
                ctx, tgt = buf[int(bi)]
                for m in MODALITIES:
                    batch_ctx[m].append(ctx[m])
                batch_targets.append(tgt)

            norm_inputs = {}
            for m in MODALITIES:
                t = torch.as_tensor(np.stack(batch_ctx[m], axis=0), dtype=torch.float32, device=device)
                t = torch.nan_to_num(t, nan=0.0)
                norm_inputs[m] = model.normalize(m, t)

            bsz, seq_len, _ = norm_inputs[modality].shape
            masks = torch.ones((bsz, seq_len, len(MODALITIES)), dtype=torch.float32, device=device)
            masks[:, -5:, mod_idx] = 0.0
            norm_inputs[modality][:, -5:, :] = 0.0

            out = model(norm_inputs, masks, masks)
            mu_norm, log_var_norm = out["recon"][modality]
            tgt_t = torch.as_tensor(np.stack(batch_targets, axis=0), dtype=torch.float32, device=device)
            tgt_norm = model.normalize(modality, tgt_t)

            loss = gaussian_nll(tgt_norm, mu_norm, log_var_norm).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        # Restore grad flags
        for p in model.parameters():
            p.requires_grad = True
        model.eval()
        return final_loss
