"""Uncertainty Quantification, Variance Decomposition, Temperature Scaling & Honesty Rules.

Uses 20-pass MC Dropout + heteroscedastic decoder outputs to decompose total
predictive uncertainty into:
    - Aleatoric variance (irreducible sensor/world noise)
    - Epistemic variance (model disagreement across stochastic passes)
    - Normalized classification entropy (triggers UNCERTAIN refusal above threshold)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .fusion import ProvenanceGuard, SenseFusionNet, build_sequences
from .schema import (
    MACHINE_STATES,
    MODALITIES,
    MODALITY_FEATURES,
    UNCERTAIN_LABEL,
    FusedState,
    ModalityState,
    ModalityStatus,
    Provenance,
)


class UncertaintyEngine:
    """MC Dropout + heteroscedastic variance engine with temperature calibration."""

    def __init__(
        self,
        entropy_threshold: float = 0.60,
        temperature: float = 1.0,
        z_95: float = 1.96,
    ) -> None:
        self.entropy_threshold = float(entropy_threshold)
        self.temperature = float(temperature)
        self.z_95 = float(z_95)
        self._pre_calib_coverage: float = 0.95
        self._post_calib_coverage: float = 0.95
        self._per_modality_coverage: Dict[str, float] = {m: 0.95 for m in MODALITIES}

    @staticmethod
    def _normalized_entropy(probs: np.ndarray) -> float:
        p = np.clip(probs, 1e-12, 1.0)
        ent = -float(np.sum(p * np.log(p)))
        return float(np.clip(ent / math.log(len(probs)), 0.0, 1.0))

    @staticmethod
    def _build_narrative(
        state_label: str,
        probs: Dict[str, float],
        entropy: float,
        statuses: Dict[str, ModalityStatus],
        observed_mods: List[str],
        inferred_mods: List[str],
    ) -> str:
        top_state = max(probs, key=probs.get)
        top_prob = probs[top_state]
        if not inferred_mods:
            return (
                f"All 4 sensors healthy (OBSERVED). Diagnosed '{state_label}' "
                f"at {top_prob:.0%} confidence (entropy {entropy:.2f})."
            )
        obs_str = ", ".join(observed_mods) if observed_mods else "none"
        inf_str = ", ".join(inferred_mods)
        reasons = [statuses[m].reason for m in inferred_mods if m in statuses]
        reason_snippet = "; ".join(reasons)
        if state_label == UNCERTAIN_LABEL:
            return (
                f"Honest refusal -> UNCERTAIN (entropy {entropy:.2f} > {0.60:.2f}). "
                f"Inferred [{inf_str}] ({reason_snippet}); remaining [{obs_str}] give conflicting evidence "
                f"(top candidate '{top_state}' only {top_prob:.0%})."
            )
        return (
            f"Inferred [{inf_str}] from observed [{obs_str}] ({reason_snippet}). "
            f"Predicted '{state_label}' at {top_prob:.0%} confidence (entropy {entropy:.2f})."
        )

    @torch.no_grad()
    def predict(
        self,
        model: SenseFusionNet,
        raw_inputs_seq: Dict[str, np.ndarray],
        masks_seq: np.ndarray,
        rels_seq: np.ndarray,
        statuses: Dict[str, ModalityStatus],
        n_passes: int = 20,
        timestamp: float = 0.0,
        step: int = 0,
        true_state: Optional[str] = None,
        device: torch.device = torch.device("cpu"),
        blend_overrides: Optional[Dict[str, Tuple[np.ndarray, float]]] = None,
    ) -> FusedState:
        """Run MC Dropout inference and emit a provenance-tagged FusedState."""
        model.enable_mc_dropout()

        norm_inputs: Dict[str, torch.Tensor] = {}
        for mod in MODALITIES:
            arr = torch.as_tensor(raw_inputs_seq[mod], dtype=torch.float32, device=device).unsqueeze(0)
            arr = torch.nan_to_num(arr, nan=0.0)
            norm_inputs[mod] = model.normalize(mod, arr)

        masks_t = torch.as_tensor(masks_seq, dtype=torch.float32, device=device).unsqueeze(0)
        rels_t = torch.as_tensor(rels_seq, dtype=torch.float32, device=device).unsqueeze(0)

        # Stack across n_passes
        batch_inputs = {m: v.repeat(n_passes, 1, 1) for m, v in norm_inputs.items()}
        batch_masks = masks_t.repeat(n_passes, 1, 1)
        batch_rels = rels_t.repeat(n_passes, 1, 1)

        out = model(batch_inputs, batch_masks, batch_rels)
        probs_passes = F.softmax(out["logits"], dim=-1).cpu().numpy()  # (P, 5)
        mean_probs = probs_passes.mean(axis=0)
        entropy = self._normalized_entropy(mean_probs)

        state_probs = {s: float(mean_probs[i]) for i, s in enumerate(MACHINE_STATES)}
        best_state = max(state_probs, key=state_probs.get)
        state_label = UNCERTAIN_LABEL if entropy > self.entropy_threshold else best_state

        observed_mods = [
            m
            for m in MODALITIES
            if statuses[m].state == ModalityState.OK and statuses[m].reliability >= 0.45
        ]
        inferred_mods = [m for m in MODALITIES if m not in observed_mods]

        reconstructed: Dict[str, Dict[str, Any]] = {}
        for mod in MODALITIES:
            feat_names = MODALITY_FEATURES[mod]
            mu_norm, lv_norm = out["recon"][mod]
            mu_phys, var_phys = model.denormalize(mod, mu_norm, lv_norm)
            mu_np = mu_phys.cpu().numpy()  # (P, D)
            var_np = var_phys.cpu().numpy()  # (P, D)

            recon_mean = mu_np.mean(axis=0)
            aleatoric_var = var_np.mean(axis=0)
            epistemic_var = mu_np.var(axis=0)
            total_var = self.temperature * np.maximum(aleatoric_var + epistemic_var, 1e-8)
            total_std = np.sqrt(total_var)

            # Raw observation at current tick (last row of sequence)
            raw_cur = np.asarray(raw_inputs_seq[mod][-1], dtype=np.float32)
            is_observed = mod in observed_mods and np.isfinite(raw_cur).all()

            if is_observed:
                provenance = Provenance.OBSERVED
                sources = [mod]
                display_vals = raw_cur.copy()
                # Optional smooth handoff blend during first few steps back from outage
                if blend_overrides and mod in blend_overrides:
                    prev_inf, alpha_obs = blend_overrides[mod]
                    display_vals = alpha_obs * raw_cur + (1.0 - alpha_obs) * prev_inf
                confidence = float(statuses[mod].reliability)
            else:
                provenance = Provenance.INFERRED
                sources = list(observed_mods) if observed_mods else ["temporal_history"]
                display_vals = recon_mean
                confidence = float(np.clip(1.0 - entropy, 0.05, 0.99))

            lower = recon_mean - self.z_95 * total_std
            upper = recon_mean + self.z_95 * total_std

            reconstructed[mod] = {
                "values": {f: float(display_vals[i]) for i, f in enumerate(feat_names)},
                "inferred_values": {f: float(recon_mean[i]) for i, f in enumerate(feat_names)},
                "observed_values": {
                    f: (None if not np.isfinite(raw_cur[i]) else float(raw_cur[i]))
                    for i, f in enumerate(feat_names)
                },
                "lower": {f: float(lower[i]) for i, f in enumerate(feat_names)},
                "upper": {f: float(upper[i]) for i, f in enumerate(feat_names)},
                "std": {f: float(total_std[i]) for i, f in enumerate(feat_names)},
                "aleatoric_var": {f: float(aleatoric_var[i]) for i, f in enumerate(feat_names)},
                "epistemic_var": {f: float(epistemic_var[i]) for i, f in enumerate(feat_names)},
                "provenance": provenance.value,
                "sources": sources,
                "confidence": confidence,
            }

        narrative = self._build_narrative(
            state_label=state_label,
            probs=state_probs,
            entropy=entropy,
            statuses=statuses,
            observed_mods=observed_mods,
            inferred_mods=inferred_mods,
        )

        fused = FusedState(
            timestamp=float(timestamp),
            step=int(step),
            state_probs=state_probs,
            state_label=state_label,
            entropy=entropy,
            per_modality=statuses,
            reconstructed=reconstructed,
            provenance_summary={
                "observed": observed_mods,
                "inferred": inferred_mods,
                "observed_count": len(observed_mods),
                "inferred_count": len(inferred_mods),
                "temperature": self.temperature,
            },
            narrative=narrative,
            true_state=true_state,
        )

        # Evaluate downstream action gates via ProvenanceGuard
        fused.action_gates = {
            "emergency_stop": ProvenanceGuard.policy("emergency_stop", fused),
            "flag_for_inspection": ProvenanceGuard.policy("flag_for_inspection", fused),
            "log_telemetry": ProvenanceGuard.policy("log_telemetry", fused),
        }
        return fused

    @torch.no_grad()
    def fit_temperature(
        self,
        model: SenseFusionNet,
        df_val: pd.DataFrame,
        n_passes: int = 16,
        target_coverage: float = 0.95,
        device: torch.device = torch.device("cpu"),
    ) -> float:
        """Calibrate scalar variance temperature on held-out single-modality outage episodes."""
        model.enable_mc_dropout()
        norm_stats = {
            mod: (
                getattr(model, f"norm_mean_{mod}").cpu().numpy(),
                getattr(model, f"norm_std_{mod}").cpu().numpy(),
            )
            for mod in MODALITIES
        }
        seq_inputs, seq_masks, _ = build_sequences(df_val, norm_stats, seq_len=model.seq_len, stride=8)
        n_seq = min(len(seq_masks), 160)
        seq_inputs = {m: v[:n_seq].to(device) for m, v in seq_inputs.items()}
        seq_masks = seq_masks[:n_seq].to(device)

        z_sq_all: List[np.ndarray] = []
        per_mod_z_sq: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITIES}

        for idx, mod in enumerate(MODALITIES):
            m_mask = seq_masks.clone()
            m_inputs = {m: v.clone() for m, v in seq_inputs.items()}
            m_mask[:, -5:, idx] = 0.0
            m_inputs[mod][:, -5:, :] = 0.0

            mean_b, std_b = getattr(model, f"norm_mean_{mod}"), getattr(model, f"norm_std_{mod}")
            true_phys = (seq_inputs[mod][:, -1, :] * std_b + mean_b).cpu().numpy()

            mus, vars_ = [], []
            for _ in range(n_passes):
                out = model(m_inputs, m_mask, m_mask)
                mu_n, lv_n = out["recon"][mod]
                mu_p, var_p = model.denormalize(mod, mu_n, lv_n)
                mus.append(mu_p.cpu().numpy())
                vars_.append(var_p.cpu().numpy())

            mu_stack = np.stack(mus, axis=0)
            var_stack = np.stack(vars_, axis=0)
            pred_mean = mu_stack.mean(axis=0)
            total_var = np.maximum(var_stack.mean(axis=0) + mu_stack.var(axis=0), 1e-8)

            z_sq = ((true_phys - pred_mean) ** 2) / total_var
            z_sq_all.append(z_sq.reshape(-1))
            per_mod_z_sq[mod].append(z_sq.reshape(-1))

        all_z_sq = np.concatenate(z_sq_all)
        pre_cov = float(np.mean(all_z_sq <= (self.z_95 ** 2)))
        q_val = float(np.quantile(all_z_sq, target_coverage))
        temp = float(np.clip(q_val / (self.z_95 ** 2), 0.35, 8.0))
        post_cov = float(np.mean(all_z_sq <= temp * (self.z_95 ** 2)))

        self.temperature = temp
        self._pre_calib_coverage = pre_cov
        self._post_calib_coverage = post_cov
        self._per_modality_coverage = {
            m: float(np.mean(np.concatenate(per_mod_z_sq[m]) <= temp * (self.z_95 ** 2)))
            for m in MODALITIES
        }
        return temp

    def coverage_report(self) -> Dict[str, Any]:
        """Return nominal vs empirical 95% interval coverage report."""
        return {
            "nominal": 0.95,
            "pre_calibration_empirical": float(self._pre_calib_coverage),
            "post_calibration_empirical": float(self._post_calib_coverage),
            "temperature": float(self.temperature),
            "per_modality": dict(self._per_modality_coverage),
        }
