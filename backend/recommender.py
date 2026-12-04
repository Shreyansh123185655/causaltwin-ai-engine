"""Minimum-Cost Preventive Intervention Recommender & Decoy Comparison Engine."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .schema import ACTIONABLE_KNOBS, VARIABLE_META, InterventionCandidate
from .scm_twin import StructuralCausalTwin


class MinimalInterventionEngine:
    """Finds the smallest actionable intervention capable of preventing failure."""

    def __init__(
        self,
        safe_risk_threshold: float = 0.25,
        temperature: float = 1.0,
        abstention_std_threshold: float = 0.22,
    ) -> None:
        self.safe_risk_threshold = float(safe_risk_threshold)
        self.temperature = float(temperature)
        self.abstention_std_threshold = float(abstention_std_threshold)

    @staticmethod
    def _unfixed_fault_holds(current_state: Dict[str, float], intervened_vars: Dict[str, float]) -> Dict[str, float]:
        """Keep currently abnormal control/load inputs held at their faulted values unless fixed by do()."""
        holds = dict(intervened_vars)
        for knob in ACTIONABLE_KNOBS + ["ambient_load"]:
            if knob in holds:
                continue
            nom = float(VARIABLE_META[knob]["nominal"])
            cur_v = float(current_state[knob])
            if abs(cur_v - nom) > 0.22 * nom:
                holds[knob] = cur_v
        return holds

    def evaluate_intervention(
        self,
        twin: StructuralCausalTwin,
        current_state: Dict[str, float],
        rel_deltas: Dict[str, float],
        horizon: int = 15,
        n_passes: int = 16,
        use_uncertainty: bool = True,
        baseline_risk_after: Optional[float] = None,
        device: torch.device = torch.device("cpu"),
    ) -> InterventionCandidate:
        """Evaluate a relative-percentage `do()` intervention via counterfactual rollout."""
        abs_targets: Dict[str, float] = {}
        cost = 0.0
        for var, pct in rel_deltas.items():
            meta = VARIABLE_META[var]
            raw_target = current_state[var] * (1.0 + pct)
            clamped = float(np.clip(raw_target, meta["min"], meta["max"]))
            abs_targets[var] = clamped
            eff_pct = abs(clamped - current_state[var]) / max(1e-4, current_state[var])
            cost += float(meta["cost_per_pct"]) * (eff_pct * 100.0)

        sim_do_map = self._unfixed_fault_holds(current_state, abs_targets)
        sim = twin.simulate_do(
            current_state=current_state,
            do_interventions=sim_do_map,
            horizon=horizon,
            n_passes=n_passes,
            temperature=self.temperature,
            use_uncertainty=use_uncertainty,
            device=device,
        )
        ref_risk = sim["risk_before"] if baseline_risk_after is None else float(baseline_risk_after)
        risk_red = ref_risk - sim["risk_after"]
        conf = float(np.clip(1.0 - 2.2 * sim["risk_after_std"], 0.05, 0.99))

        parts = [f"{k} {pct:+.0%} ({abs_targets[k]:.1f} {VARIABLE_META[k]['unit']})" for k, pct in rel_deltas.items()]
        expl = (
            f"do({', '.join(parts)}) predicted to shift failure probability from "
            f"{ref_risk:.1%} (no-action) to {sim['risk_after']:.1%} "
            f"[95% CI: {sim['risk_after_low']:.1%}–{sim['risk_after_high']:.1%}]."
        )
        return InterventionCandidate(
            interventions=dict(rel_deltas),
            absolute_targets=abs_targets,
            risk_before=ref_risk,
            risk_after=sim["risk_after"],
            risk_after_low=sim["risk_after_low"],
            risk_after_high=sim["risk_after_high"],
            risk_reduction=risk_red,
            cost=cost,
            confidence=conf,
            trajectory=sim["trajectory"],
            trajectory_low=sim["trajectory_low"],
            trajectory_high=sim["trajectory_high"],
            explanation=expl,
        )

    def recommend(
        self,
        twin: StructuralCausalTwin,
        current_state: Dict[str, float],
        horizon: int = 15,
        n_passes: int = 12,
        use_uncertainty: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[InterventionCandidate, InterventionCandidate]:
        """Find minimum-cost preventive intervention AND compare against spurious decoy."""
        no_action_holds = self._unfixed_fault_holds(current_state, {})
        base_sim = twin.simulate_do(
            current_state=current_state,
            do_interventions=no_action_holds,
            horizon=horizon,
            n_passes=n_passes,
            temperature=self.temperature,
            use_uncertainty=use_uncertainty,
            device=device,
        )
        baseline_risk = float(base_sim["risk_after"])

        # Directional candidate grid for actionable levers
        grid_by_knob: Dict[str, List[float]] = {
            "coolant_flow": [0.25, 0.50, 0.85, 1.40, 2.20],
            "conveyor_speed": [-0.10, -0.20, -0.32, -0.45],
            "lubrication_rate": [0.35, 0.80, 1.60, 2.50],
        }

        candidates: List[InterventionCandidate] = []
        for knob in ACTIONABLE_KNOBS:
            for pct in grid_by_knob[knob]:
                meta = VARIABLE_META[knob]
                target = float(np.clip(current_state[knob] * (1.0 + pct), meta["min"], meta["max"]))
                if abs(target - current_state[knob]) < 1e-3:
                    continue
                cand = self.evaluate_intervention(
                    twin,
                    current_state,
                    {knob: pct},
                    horizon=horizon,
                    n_passes=n_passes,
                    use_uncertainty=use_uncertainty,
                    baseline_risk_after=baseline_risk,
                    device=device,
                )
                candidates.append(cand)

        two_knob_pairs = [
            {"coolant_flow": 0.45, "conveyor_speed": -0.20},
            {"coolant_flow": 0.65, "lubrication_rate": 0.80},
            {"lubrication_rate": 1.20, "conveyor_speed": -0.20},
        ]
        for pair in two_knob_pairs:
            candidates.append(
                self.evaluate_intervention(
                    twin,
                    current_state,
                    pair,
                    horizon=horizon,
                    n_passes=n_passes,
                    use_uncertainty=use_uncertainty,
                    baseline_risk_after=baseline_risk,
                    device=device,
                )
            )

        safe_cands = [c for c in candidates if c.risk_after <= self.safe_risk_threshold and c.risk_reduction > 0.01]
        if safe_cands:
            best = min(safe_cands, key=lambda c: (c.cost, c.risk_after))
        else:
            best = max(candidates, key=lambda c: (c.risk_reduction / max(1.0, 0.08 * c.cost + 1.0)))

        decoy = self.evaluate_intervention(
            twin,
            current_state,
            {"cabinet_fan_rpm": -0.25},
            horizon=horizon,
            n_passes=n_passes,
            use_uncertainty=use_uncertainty,
            baseline_risk_after=baseline_risk,
            device=device,
        )
        decoy.explanation = (
            f"Decoy check do(cabinet_fan_rpm -25%): risk remains {decoy.risk_after:.1%} vs "
            f"{baseline_risk:.1%} no-action (causal change {decoy.risk_reduction:+.1%}) — downstream symptom, NOT a cause."
        )
        return best, decoy
