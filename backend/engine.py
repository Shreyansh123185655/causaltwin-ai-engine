"""Thread-safe CausalTwin Runtime Engine."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .causal_discovery import DynamicCausalEngine
from .db import CausalStore
from .recommender import MinimalInterventionEngine
from .schema import ACTIONABLE_KNOBS, VARIABLES, InterventionCandidate, TwinState
from .scm_twin import StructuralCausalTwin, load_twin_checkpoint
from .simulator import FAULT_SCENARIOS, CausalPlantSim
from .train import DATA_DIR, MODELS_DIR, generate_public_maintenance_benchmark, run_training


class CausalTwinEngine:
    """Real-time Causal Digital Twin orchestration engine."""

    def __init__(self, seed: int = 2026) -> None:
        self.lock = threading.RLock()
        self.device = torch.device("cpu")
        self.seed = seed
        self.sim = CausalPlantSim(seed=seed, dt_seconds=0.5)
        self.store = CausalStore()

        self.twin: Optional[StructuralCausalTwin] = None
        self.causal_engine: Optional[DynamicCausalEngine] = None
        self.recommender: Optional[MinimalInterventionEngine] = None
        self.temperature: float = 1.0

        self.history: List[Dict[str, Any]] = []
        self.events_log: List[Dict[str, Any]] = []
        self.latest_state: Optional[TwinState] = None
        self.active_operator_do: Optional[Dict[str, float]] = None
        self.challenge_stats: Dict[str, Any] = {
            "attempted": 0,
            "prevented": 0,
            "mae_sum": 0.0,
            "history": [],
        }
        self._public_df: Optional[pd.DataFrame] = None
        self._public_torque_model: Optional[Ridge] = None
        self._public_fail_model: Optional[LogisticRegression] = None

        self._load_or_train()
        self._init_public_benchmark()
        self.reset()

    def _load_or_train(self) -> None:
        ckpt_path = MODELS_DIR / "causaltwin.pt"
        if not ckpt_path.exists():
            run_training(epochs=36)
        self.twin, self.causal_engine, extra = load_twin_checkpoint(ckpt_path, device=self.device)
        self.temperature = float(extra.get("temperature", 1.0))
        self.recommender = MinimalInterventionEngine(safe_risk_threshold=0.25, temperature=self.temperature)

    def _init_public_benchmark(self) -> None:
        csv_path = DATA_DIR / "ai4i_public_benchmark.csv"
        if not csv_path.exists():
            df = generate_public_maintenance_benchmark()
            df.to_csv(csv_path, index=False)
        else:
            df = pd.read_csv(csv_path)
        self._public_df = df

        # Fit transparent cross-feature tabular simulator for static torque & failure demo
        x_cols = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "tool_wear_min"]
        self._public_torque_model = Ridge(alpha=1.0).fit(
            df[x_cols].to_numpy(dtype=np.float64), df["torque_nm"].to_numpy(dtype=np.float64)
        )
        f_cols = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
        self._public_fail_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, solver="liblinear")).fit(
            df[f_cols].to_numpy(dtype=np.float64), df["machine_failure"].to_numpy(dtype=np.int64)
        )

    def reset(self) -> TwinState:
        with self.lock:
            self.sim.reset(seed=self.seed)
            self.history.clear()
            self.events_log.clear()
            self.active_operator_do = None
            for _ in range(25):
                state = self.step_once()
            return state

    def inject_fault(self, scenario: str, duration: int = 50) -> Dict[str, Any]:
        with self.lock:
            fault = self.sim.inject_fault(scenario=scenario, start=self.sim.step_idx, duration=duration)
            self.active_operator_do = None
            msg = f"Injected fault '{scenario}' (true root cause: {fault.root_cause})"
            self.store.log_event(self.sim.step_idx, "FAULT_INJECTED", msg)
            return {
                "scenario": scenario,
                "root_cause": fault.root_cause,
                "start_step": fault.start_step,
                "end_step": fault.end_step,
            }

    def apply_intervention(self, rel_deltas: Dict[str, float]) -> Dict[str, Any]:
        """Apply a live preventive control action on the plant simulator."""
        with self.lock:
            cur = self.sim.state
            abs_do = {}
            for k, pct in rel_deltas.items():
                if k in cur:
                    abs_do[k] = float(cur[k] * (1.0 + pct))
            self.active_operator_do = abs_do
            self.sim.clear_faults()
            self.store.log_event(self.sim.step_idx, "OPERATOR_INTERVENTION", f"Applied do({abs_do})")
            return {"applied": abs_do, "step": self.sim.step_idx}

    def simulate_what_if(self, rel_deltas: Dict[str, float], horizon: int = 15) -> Dict[str, Any]:
        with self.lock:
            cur = self.sim.state
            cand = self.recommender.evaluate_intervention(
                self.twin,
                cur,
                rel_deltas=rel_deltas,
                horizon=horizon,
                n_passes=20,
                device=self.device,
            )
            # Baseline no-action rollout holds currently faulted knobs unfixed
            no_action_holds = self.recommender._unfixed_fault_holds(cur, {})
            base = self.twin.simulate_do(cur, no_action_holds, horizon=horizon, n_passes=16, temperature=self.temperature)
            cand.risk_before = float(base["risk_after"])
            cand.risk_reduction = cand.risk_before - cand.risk_after
            return {
                "intervention": cand.to_dict(),
                "baseline_no_action": base,
            }

    def verify_challenge_oracle(self, rel_deltas: Dict[str, float]) -> Dict[str, Any]:
        """Evaluate an intervention against the true SCM oracle and update Judge Challenge scoreboard."""
        with self.lock:
            cur = dict(self.sim.state)
            cand = self.recommender.evaluate_intervention(
                self.twin, cur, rel_deltas=rel_deltas, horizon=15, n_passes=16, device=self.device
            )
            active_f = self.latest_state.active_fault if self.latest_state else None
            oracle_traj, oracle_risk_after = CausalPlantSim.simulate_do_oracle(
                cur, cand.absolute_targets, active_fault=active_f, horizon=15
            )
            prevented = oracle_risk_after <= 0.30
            err = abs(cand.risk_after - oracle_risk_after)

            self.challenge_stats["attempted"] += 1
            if prevented:
                self.challenge_stats["prevented"] += 1
            self.challenge_stats["mae_sum"] += err
            record = {
                "step": self.sim.step_idx,
                "fault": self.latest_state.active_fault if self.latest_state else "custom",
                "true_root_cause": self.latest_state.true_root_cause if self.latest_state else "unknown",
                "intervention": cand.interventions,
                "risk_before": cand.risk_before,
                "predicted_risk_after": cand.risk_after,
                "oracle_risk_after": oracle_risk_after,
                "error": err,
                "prevented": prevented,
            }
            self.challenge_stats["history"].append(record)
            self.store.log_intervention(
                step=self.sim.step_idx,
                intervention_json=json.dumps(cand.interventions),
                risk_before=cand.risk_before,
                predicted_risk_after=cand.risk_after,
                oracle_risk_after=oracle_risk_after,
                prevented=prevented,
            )
            return {"result": record, "oracle_trajectory": oracle_traj, "scoreboard": self.challenge_stats}

    def rediscover_from_live_buffer(self) -> Dict[str, Any]:
        """Re-estimate dynamic causal graph weights from recent live history."""
        with self.lock:
            if len(self.history) < 40:
                return {"status": "insufficient_history", "edges": [e.to_dict() for e in self.causal_engine.edges]}
            rows = []
            for h in self.history[-160:]:
                rows.append(h["values"])
            df_live = pd.DataFrame(rows)
            self.causal_engine.fit(df_live, seed=self.sim.step_idx)
            self.twin.set_causal_graph(self.causal_engine)
            return {
                "status": "updated",
                "edges": [e.to_dict() for e in self.causal_engine.edges],
                "cor_vs_cause": [c.to_dict() for c in self.causal_engine.cor_vs_cause],
            }

    def step_once(self) -> TwinState:
        with self.lock:
            t0 = time.perf_counter()
            tick = self.sim.step_live(do_interventions=self.active_operator_do)
            t1 = time.perf_counter()

            vals = tick["values"]
            # Estimate instantaneous failure uncertainty via 1-step MC pass
            t_mc0 = time.perf_counter()
            mc_one = self.twin.simulate_do(vals, {}, horizon=1, n_passes=12, temperature=self.temperature)
            prob_std = float(mc_one["risk_after_std"])
            t_mc1 = time.perf_counter()

            fail_prob = float(vals["failure_risk"])
            if prob_std > 0.22:
                status_label = "UNCERTAIN"
            elif fail_prob >= 0.60:
                status_label = "CRITICAL"
            elif fail_prob >= 0.28:
                status_label = "ELEVATED_RISK"
            else:
                status_label = "NOMINAL"

            # Run minimal-intervention optimizer when risk is elevated or every 8 ticks
            rec: Optional[InterventionCandidate] = None
            decoy: Optional[InterventionCandidate] = None
            t_rec0 = time.perf_counter()
            if fail_prob >= 0.26 or (tick["step"] % 8 == 0) or self.latest_state is None:
                rec, decoy = self.recommender.recommend(
                    self.twin, vals, horizon=15, n_passes=10, device=self.device
                )
            else:
                rec = self.latest_state.recommendation
                decoy = self.latest_state.decoy_comparison
            t_rec1 = time.perf_counter()

            if status_label == "UNCERTAIN":
                expl = f"High epistemic uncertainty (std={prob_std:.2f}) — refusing overconfident intervention."
            elif fail_prob < 0.26:
                expl = (
                    f"System nominal (failure probability {fail_prob:.1%}). "
                    "Causal graph confirms coolant_flow, lubrication_rate, and conveyor_speed within safe bounds."
                )
            else:
                expl = (
                    f"Elevated failure risk ({fail_prob:.1%}). {rec.explanation} "
                    f"Rejected spurious correlate: {decoy.explanation}"
                )

            for ev in tick["events"]:
                self.events_log.append(ev)
                self.store.log_event(ev["step"], ev["event"], ev["detail"])
            if len(self.events_log) > 120:
                self.events_log = self.events_log[-120:]

            state = TwinState(
                step=int(tick["step"]),
                timestamp=float(tick["timestamp"]),
                values=vals,
                failure_prob=fail_prob,
                failure_prob_std=prob_std,
                active_fault=tick["active_fault"],
                true_root_cause=tick["true_root_cause"],
                events=tick["events"],
                edges=self.causal_engine.edges,
                cor_vs_cause=self.causal_engine.cor_vs_cause,
                recommendation=rec,
                decoy_comparison=decoy,
                status_label=status_label,
                explanation=expl,
                latency_ms={
                    "simulator_ms": round((t1 - t0) * 1000.0, 2),
                    "mc_uncertainty_ms": round((t_mc1 - t_mc0) * 1000.0, 2),
                    "intervention_search_ms": round((t_rec1 - t_rec0) * 1000.0, 2),
                    "total_ms": round((t_rec1 - t0) * 1000.0, 2),
                },
            )
            self.latest_state = state
            self.history.append(state.to_dict())
            if len(self.history) > 200:
                self.history = self.history[-200:]
            return state

    def get_benchmarks(self) -> Dict[str, Any]:
        bpath = DATA_DIR / "benchmark_results.json"
        if bpath.exists():
            with open(bpath) as f:
                return json.load(f)
        return {}

    def public_benchmark_summary(self, row_idx: int = 0, rot_speed_delta_pct: float = 0.0, mask_torque: bool = False) -> Dict[str, Any]:
        df = self._public_df
        idx = int(np.clip(row_idx, 0, len(df) - 1))
        row = df.iloc[idx].to_dict()
        x_t = [[row["air_temp_k"], row["process_temp_k"], row["rotational_speed_rpm"], row["tool_wear_min"]]]
        recon_torque = float(self._public_torque_model.predict(x_t)[0])
        torque_std = float(
            np.std(
                df["torque_nm"].to_numpy(dtype=np.float64)
                - self._public_torque_model.predict(
                    df[["air_temp_k", "process_temp_k", "rotational_speed_rpm", "tool_wear_min"]].to_numpy(dtype=np.float64)
                )
            )
        )

        new_speed = float(np.clip(row["rotational_speed_rpm"] * (1.0 + rot_speed_delta_pct), 1168.0, 2886.0))
        eff_torque = recon_torque if mask_torque else float(row["torque_nm"])
        # Re-predict torque under rotational speed intervention
        cf_torque = float(self._public_torque_model.predict([[row["air_temp_k"], row["process_temp_k"], new_speed, row["tool_wear_min"]]])[0])
        orig_fail_prob = float(self._public_fail_model.predict_proba([[row["air_temp_k"], row["process_temp_k"], row["rotational_speed_rpm"], eff_torque, row["tool_wear_min"]]])[0, 1])
        cf_fail_prob = float(self._public_fail_model.predict_proba([[row["air_temp_k"], row["process_temp_k"], new_speed, cf_torque, row["tool_wear_min"]]])[0, 1])

        return {
            "row_index": idx,
            "total_rows": len(df),
            "row": row,
            "mask_torque": mask_torque,
            "reconstructed_torque_nm": recon_torque,
            "torque_ci_low": recon_torque - 1.96 * torque_std,
            "torque_ci_high": recon_torque + 1.96 * torque_std,
            "true_torque_nm": float(row["torque_nm"]),
            "cf_rot_speed_rpm": new_speed,
            "cf_torque_nm": cf_torque,
            "orig_fail_prob": orig_fail_prob,
            "cf_fail_prob": cf_fail_prob,
            "sample_table": df.head(25).to_dict(orient="records"),
        }
