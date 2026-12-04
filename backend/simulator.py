"""Structural Causal Model (SCM) Industrial Plant Simulator & True Do-Calculus Oracle.

Models an 8-variable turbine-conveyor cooling subsystem + failure probability
with:
    - True lagged causal physics (coolant_flow, lubrication_rate, conveyor_speed,
      ambient_load -> motor_current, bearing_vibration -> core_temp -> failure_risk)
    - Deliberate correlational trap (`cabinet_fan_rpm` responds strongly to core_temp
      and ambient_load, giving ~0.9 observational correlation with failure, while
      having ZERO causal effect on preventing failure!)
    - Heterogeneous discrete event stream
    - Exact `simulate_do(...)` interventional oracle for ground-truth evaluation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .schema import FEATURE_VARIABLES, VARIABLE_META, VARIABLES


FAULT_SCENARIOS = (
    "coolant_starvation",
    "bearing_dry_run",
    "overload_surge",
    "spurious_fan_trap",
)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0))))


@dataclass
class ActiveFault:
    name: str
    root_cause: str
    start_step: int
    duration: int

    @property
    def end_step(self) -> int:
        return self.start_step + self.duration

    def is_active(self, step: int) -> bool:
        return self.start_step <= step < self.end_step


class CausalPlantSim:
    """Seedable dynamic SCM simulator with fault injection and interventional oracle."""

    def __init__(self, seed: int = 42, dt_seconds: float = 0.5) -> None:
        self.seed = int(seed)
        self.dt_seconds = float(dt_seconds)
        self.rng = np.random.default_rng(self.seed)
        self._faults: List[ActiveFault] = []
        self.reset(seed=self.seed)

    def reset(self, seed: Optional[int] = None, keep_faults: bool = False) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if not keep_faults:
            self._faults.clear()
        self.step_idx = 0
        self.state: Dict[str, float] = {
            v: float(VARIABLE_META[v]["nominal"]) for v in VARIABLES
        }
        # Set consistent nominal equilibrium
        self.state["motor_current"] = 25.8
        self.state["bearing_vibration"] = 2.35
        self.state["core_temp"] = 56.5
        self.state["cabinet_fan_rpm"] = 1620.0
        self.state["failure_risk"] = 0.04

    def inject_fault(self, scenario: str, start: Optional[int] = None, duration: int = 45) -> ActiveFault:
        if scenario not in FAULT_SCENARIOS:
            raise ValueError(f"Unknown fault scenario '{scenario}'. Choose from {FAULT_SCENARIOS}.")
        root_map = {
            "coolant_starvation": "coolant_flow",
            "bearing_dry_run": "lubrication_rate",
            "overload_surge": "conveyor_speed",
            "spurious_fan_trap": "coolant_flow",  # Hidden coolant drop while fan surges dramatically
        }
        st = self.step_idx if start is None else int(start)
        fault = ActiveFault(name=scenario, root_cause=root_map[scenario], start_step=st, duration=int(duration))
        self._faults = [f for f in self._faults if f.end_step <= st]
        self._faults.append(fault)
        return fault

    def clear_faults(self) -> None:
        self._faults.clear()

    @staticmethod
    def _scm_transition(
        prev: Dict[str, float],
        rng: np.random.Generator,
        active_fault: Optional[str] = None,
        do_interventions: Optional[Dict[str, float]] = None,
        noise_scale: float = 1.0,
        regime_shift: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Single-step Structural Causal Model transition (supports graph mutilation `do`)."""
        do_interventions = do_interventions or {}
        regime_shift = regime_shift or {}

        def n(std: float) -> float:
            return float(rng.normal(0.0, std * noise_scale)) if noise_scale > 0 else 0.0

        # 1. Exogenous & partially PID-coupled control knobs
        if "conveyor_speed" in do_interventions:
            conveyor_speed = float(do_interventions["conveyor_speed"])
        else:
            target_speed = 120.0 + regime_shift.get("conveyor_speed", 0.0)
            if active_fault == "overload_surge":
                target_speed = 178.0
            conveyor_speed = 0.78 * prev["conveyor_speed"] + 0.22 * target_speed + n(3.2)

        if "ambient_load" in do_interventions:
            ambient_load = float(do_interventions["ambient_load"])
        else:
            target_load = 55.0 + regime_shift.get("ambient_load", 0.0)
            if active_fault in ("overload_surge", "spurious_fan_trap"):
                target_load = 88.0 if active_fault == "overload_surge" else 76.0
            ambient_load = 0.85 * prev["ambient_load"] + 0.15 * target_load + n(2.8)

        if "lubrication_rate" in do_interventions:
            lubrication_rate = float(do_interventions["lubrication_rate"])
        else:
            target_lube = 10.0 + regime_shift.get("lubrication_rate", 0.0)
            if active_fault == "bearing_dry_run":
                target_lube = 1.8
            lubrication_rate = 0.78 * prev["lubrication_rate"] + 0.22 * target_lube + n(0.35)

        if "coolant_flow" in do_interventions:
            coolant_flow = float(do_interventions["coolant_flow"])
        else:
            # Mild PID confounding in normal operation creates realistic observational correlation issues
            pid_assist = 0.12 * (prev["core_temp"] - 56.5)
            target_cool = 18.0 + pid_assist + regime_shift.get("coolant_flow", 0.0)
            if active_fault in ("coolant_starvation", "spurious_fan_trap"):
                target_cool = 4.8
            coolant_flow = 0.65 * prev["coolant_flow"] + 0.35 * target_cool + n(0.45)

        conveyor_speed = float(np.clip(conveyor_speed, 30.0, 200.0))
        ambient_load = float(np.clip(ambient_load, 15.0, 100.0))
        lubrication_rate = float(np.clip(lubrication_rate, 1.0, 20.0))
        coolant_flow = float(np.clip(coolant_flow, 4.0, 30.0))

        # 2. Structural equations for intermediate physical states (lag-1 causal dependencies)
        if "motor_current" in do_interventions:
            motor_current = float(do_interventions["motor_current"])
        else:
            eq_curr = 6.2 + 0.105 * prev["conveyor_speed"] + 0.125 * prev["ambient_load"]
            motor_current = 0.68 * prev["motor_current"] + 0.32 * eq_curr + n(0.65)
        motor_current = float(np.clip(motor_current, 5.0, 60.0))

        if "bearing_vibration" in do_interventions:
            bearing_vibration = float(do_interventions["bearing_vibration"])
        else:
            eq_vib = 0.65 + 0.012 * prev["conveyor_speed"] + 9.0 / max(1.1, prev["lubrication_rate"])
            bearing_vibration = 0.62 * prev["bearing_vibration"] + 0.38 * eq_vib + n(0.18)
        bearing_vibration = float(np.clip(bearing_vibration, 0.3, 15.0))

        if "core_temp" in do_interventions:
            core_temp = float(do_interventions["core_temp"])
        else:
            eq_temp = (
                44.0
                + 1.18 * prev["motor_current"]
                + 2.85 * prev["bearing_vibration"]
                - 1.55 * prev["coolant_flow"]
            )
            core_temp = 0.65 * prev["core_temp"] + 0.35 * eq_temp + n(0.70)
        core_temp = float(np.clip(core_temp, 25.0, 125.0))

        # 3. Downstream spurious symptom (driven by core_temp & ambient_load, ZERO outgoing causal path!)
        if "cabinet_fan_rpm" in do_interventions:
            cabinet_fan_rpm = float(do_interventions["cabinet_fan_rpm"])
        else:
            fan_boost = 480.0 if active_fault == "spurious_fan_trap" else 0.0
            eq_fan = 540.0 + 18.2 * prev["core_temp"] + 3.4 * prev["ambient_load"] + fan_boost
            cabinet_fan_rpm = 0.68 * prev["cabinet_fan_rpm"] + 0.32 * eq_fan + n(28.0)
        cabinet_fan_rpm = float(np.clip(cabinet_fan_rpm, 400.0, 3600.0))

        # 4. Outcome: Failure probability driven by thermal excess (>67°C) OR vibration excess (>3.5 mm/s)
        temp_excess = max(0.0, prev["core_temp"] - 67.0)
        vib_excess = max(0.0, prev["bearing_vibration"] - 3.5)
        logit = 0.30 * temp_excess + 1.25 * vib_excess - 2.60
        failure_risk = _sigmoid(logit)

        return {
            "coolant_flow": coolant_flow,
            "conveyor_speed": conveyor_speed,
            "lubrication_rate": lubrication_rate,
            "ambient_load": ambient_load,
            "motor_current": motor_current,
            "bearing_vibration": bearing_vibration,
            "core_temp": core_temp,
            "cabinet_fan_rpm": cabinet_fan_rpm,
            "failure_risk": failure_risk,
        }

    def _emit_events(self, vals: Dict[str, float], active: Optional[ActiveFault]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        ts = self.step_idx * self.dt_seconds
        if vals["core_temp"] > 72.0:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "THERMAL_WARNING", "detail": f"Core temp {vals['core_temp']:.1f}°C > 72°C"})
        if vals["bearing_vibration"] > 4.2:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "VIBRATION_SPIKE", "detail": f"Vibration {vals['bearing_vibration']:.2f} mm/s > 4.2"})
        if vals["coolant_flow"] < 11.5:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "COOLANT_VALVE_DROP", "detail": f"Coolant {vals['coolant_flow']:.1f} L/min"})
        if vals["lubrication_rate"] < 4.5:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "LUBE_PRESSURE_DROP", "detail": f"Lube {vals['lubrication_rate']:.1f} mL/min"})
        if vals["cabinet_fan_rpm"] > 2050.0:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "EXHAUST_FAN_SURGE", "detail": f"Fan {vals['cabinet_fan_rpm']:.0f} RPM (symptom)"})
        if active is not None and self.step_idx == active.start_step:
            events.append({"step": self.step_idx, "timestamp": ts, "event": "FAULT_ONSET", "detail": f"Fault '{active.name}' initiated"})
        return events

    def step_live(self, do_interventions: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Advance simulation by one step, applying any active fault or operator intervention."""
        active = next((f for f in self._faults if f.is_active(self.step_idx)), None)
        # Independent multi-frequency excitations so control knobs are never collinear
        s = self.step_idx
        regime_shift = {
            "conveyor_speed": 26.0 * float(np.sin(s / 17.0)),
            "ambient_load": 18.0 * float(np.sin(s / 29.0 + 1.1)),
            "coolant_flow": 4.2 * float(np.sin(s / 13.0 + 2.3)),
            "lubrication_rate": 2.8 * float(np.sin(s / 23.0 + 0.7)),
        }
        next_state = self._scm_transition(
            self.state,
            self.rng,
            active_fault=active.name if active else None,
            do_interventions=do_interventions,
            noise_scale=1.0,
            regime_shift=regime_shift,
        )
        self.state = next_state
        events = self._emit_events(next_state, active)
        payload = {
            "step": self.step_idx,
            "timestamp": self.step_idx * self.dt_seconds,
            "values": dict(next_state),
            "active_fault": active.name if active else None,
            "true_root_cause": active.root_cause if active else None,
            "events": events,
        }
        self.step_idx += 1
        return payload

    def generate(self, n_steps: int = 2500, include_random_explorations: bool = True) -> pd.DataFrame:
        """Generate observational + exploratory time-series dataset for training & discovery."""
        rows: List[Dict[str, Any]] = []
        for s in range(n_steps):
            # Occasional randomized single-knob explorations break PID confounding & expose decoy fan non-causality
            do_map = None
            if include_random_explorations and (s % 20 in (5, 6)):
                knob = ["coolant_flow", "conveyor_speed", "lubrication_rate", "ambient_load", "cabinet_fan_rpm"][(s // 20) % 5]
                lo, hi = VARIABLE_META[knob]["min"], VARIABLE_META[knob]["max"]
                do_map = {knob: float(self.rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)))}
            tick = self.step_live(do_interventions=do_map)
            row = {"step": tick["step"], "timestamp": tick["timestamp"], "active_fault": tick["active_fault"] or "none"}
            row.update(tick["values"])
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def simulate_do_oracle(
        initial_state: Dict[str, float],
        do_interventions: Dict[str, float],
        active_fault: Optional[str] = None,
        horizon: int = 15,
        seed: int = 0,
    ) -> Tuple[Dict[str, List[float]], float]:
        """Exact ground-truth SCM interventional rollout over `horizon` steps."""
        rng = np.random.default_rng(seed)
        cur = dict(initial_state)
        traj: Dict[str, List[float]] = {v: [] for v in VARIABLES}
        for _ in range(horizon):
            cur = CausalPlantSim._scm_transition(
                cur,
                rng,
                active_fault=active_fault,
                do_interventions=do_interventions,
                noise_scale=0.0,  # Expected value under true SCM
            )
            for v in VARIABLES:
                traj[v].append(float(cur[v]))
        return traj, float(cur["failure_risk"])
