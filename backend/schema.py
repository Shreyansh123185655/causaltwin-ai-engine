"""Shared frozen schemas for CausalTwin: AI That Discovers Why a System Is Failing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class NodeRole(str, Enum):
    """Causal role of a variable in the digital twin."""

    CONTROL_KNOB = "CONTROL_KNOB"
    MEDIATOR = "MEDIATOR"
    OUTCOME = "OUTCOME"
    SPURIOUS_SYMPTOM = "SPURIOUS_SYMPTOM"


class EdgeType(str, Enum):
    """Distinction between true causal mechanism and spurious/downstream correlation."""

    CAUSAL = "CAUSAL"
    SPURIOUS_CORRELATED = "SPURIOUS_CORRELATED"


VARIABLES: List[str] = [
    "coolant_flow",
    "conveyor_speed",
    "lubrication_rate",
    "ambient_load",
    "motor_current",
    "bearing_vibration",
    "core_temp",
    "cabinet_fan_rpm",
    "failure_risk",
]

FEATURE_VARIABLES: List[str] = [v for v in VARIABLES if v != "failure_risk"]

ACTIONABLE_KNOBS: List[str] = [
    "coolant_flow",
    "conveyor_speed",
    "lubrication_rate",
]

# Physical unit, nominal baseline, safe bounds, and unit intervention cost
VARIABLE_META: Dict[str, Dict[str, Any]] = {
    "coolant_flow": {
        "label": "Coolant Flow",
        "unit": "L/min",
        "nominal": 18.0,
        "min": 4.0,
        "max": 30.0,
        "cost_per_pct": 0.8,
        "role": NodeRole.CONTROL_KNOB,
    },
    "conveyor_speed": {
        "label": "Conveyor Speed",
        "unit": "RPM",
        "nominal": 120.0,
        "min": 30.0,
        "max": 200.0,
        "cost_per_pct": 1.3,  # Throughput penalty makes speed reduction slightly costlier than coolant
        "role": NodeRole.CONTROL_KNOB,
    },
    "lubrication_rate": {
        "label": "Lubrication Rate",
        "unit": "mL/min",
        "nominal": 10.0,
        "min": 1.0,
        "max": 20.0,
        "cost_per_pct": 0.9,
        "role": NodeRole.CONTROL_KNOB,
    },
    "ambient_load": {
        "label": "Ambient Line Load",
        "unit": "%",
        "nominal": 55.0,
        "min": 15.0,
        "max": 100.0,
        "cost_per_pct": 2.5,
        "role": NodeRole.MEDIATOR,
    },
    "motor_current": {
        "label": "Motor Current",
        "unit": "A",
        "nominal": 24.0,
        "min": 5.0,
        "max": 60.0,
        "cost_per_pct": 99.0,
        "role": NodeRole.MEDIATOR,
    },
    "bearing_vibration": {
        "label": "Bearing Vibration",
        "unit": "mm/s",
        "nominal": 2.2,
        "min": 0.3,
        "max": 15.0,
        "cost_per_pct": 99.0,
        "role": NodeRole.MEDIATOR,
    },
    "core_temp": {
        "label": "Core Temperature",
        "unit": "°C",
        "nominal": 58.0,
        "min": 25.0,
        "max": 125.0,
        "cost_per_pct": 99.0,
        "role": NodeRole.MEDIATOR,
    },
    "cabinet_fan_rpm": {
        "label": "Cabinet Exhaust Fan",
        "unit": "RPM",
        "nominal": 1450.0,
        "min": 400.0,
        "max": 3600.0,
        "cost_per_pct": 1.0,  # Controllable decoy/symptom: spinning or slowing it doesn't fix core failure!
        "role": NodeRole.SPURIOUS_SYMPTOM,
    },
    "failure_risk": {
        "label": "Failure Probability",
        "unit": "prob",
        "nominal": 0.08,
        "min": 0.0,
        "max": 1.0,
        "cost_per_pct": 999.0,
        "role": NodeRole.OUTCOME,
    },
}

# Ground-truth Structural Causal Graph edges (source -> target, lag)
TRUE_CAUSAL_EDGES = [
    ("conveyor_speed", "motor_current", 1),
    ("ambient_load", "motor_current", 1),
    ("conveyor_speed", "bearing_vibration", 1),
    ("lubrication_rate", "bearing_vibration", 1),
    ("motor_current", "core_temp", 1),
    ("bearing_vibration", "core_temp", 1),
    ("coolant_flow", "core_temp", 1),
    ("core_temp", "failure_risk", 1),
    ("bearing_vibration", "failure_risk", 1),
    # Spurious/downstream trap: core_temp & ambient_load drive cabinet_fan_rpm,
    # NOT the reverse! A naive correlational model confuses cabinet_fan_rpm with a cause.
    ("core_temp", "cabinet_fan_rpm", 1),
    ("ambient_load", "cabinet_fan_rpm", 1),
]


@dataclass
class CausalEdge:
    """Discovered directed causal link with confidence & uncertainty bounds."""

    source: str
    target: str
    lag: int
    weight: float
    confidence: float
    ci_low: float
    ci_high: float
    edge_type: EdgeType = EdgeType.CAUSAL

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "lag": int(self.lag),
            "weight": float(self.weight),
            "confidence": float(self.confidence),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "edge_type": self.edge_type.value,
        }


@dataclass
class CorrelationVsCausation:
    """Side-by-side separation between observational correlation and interventional causality."""

    variable: str
    obs_correlation: float
    causal_effect_on_risk: float
    classification: str  # ROOT_CAUSE | MEDIATOR | DOWNSTREAM_SYMPTOM | UNRELATED
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variable": self.variable,
            "obs_correlation": float(self.obs_correlation),
            "causal_effect_on_risk": float(self.causal_effect_on_risk),
            "classification": self.classification,
            "explanation": self.explanation,
        }


@dataclass
class InterventionCandidate:
    """Predicted downstream effect of a `do(interventions)` counterfactual simulation."""

    interventions: Dict[str, float]  # var -> relative delta pct (e.g. +0.12 for +12%)
    absolute_targets: Dict[str, float]  # var -> target value
    risk_before: float
    risk_after: float
    risk_after_low: float
    risk_after_high: float
    risk_reduction: float
    cost: float
    confidence: float
    trajectory: Dict[str, List[float]] = field(default_factory=dict)
    trajectory_low: Dict[str, List[float]] = field(default_factory=dict)
    trajectory_high: Dict[str, List[float]] = field(default_factory=dict)
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interventions": {k: float(v) for k, v in self.interventions.items()},
            "absolute_targets": {k: float(v) for k, v in self.absolute_targets.items()},
            "risk_before": float(self.risk_before),
            "risk_after": float(self.risk_after),
            "risk_after_low": float(self.risk_after_low),
            "risk_after_high": float(self.risk_after_high),
            "risk_reduction": float(self.risk_reduction),
            "cost": float(self.cost),
            "confidence": float(self.confidence),
            "trajectory": self.trajectory,
            "trajectory_low": self.trajectory_low,
            "trajectory_high": self.trajectory_high,
            "explanation": self.explanation,
        }


@dataclass
class TwinState:
    """Complete CausalTwin tick state emitted by the runtime engine."""

    step: int
    timestamp: float
    values: Dict[str, float]
    failure_prob: float
    failure_prob_std: float
    active_fault: Optional[str]
    true_root_cause: Optional[str]
    events: List[Dict[str, Any]]
    edges: List[CausalEdge]
    cor_vs_cause: List[CorrelationVsCausation]
    recommendation: Optional[InterventionCandidate]
    decoy_comparison: Optional[InterventionCandidate]
    status_label: str  # NOMINAL | ELEVATED_RISK | CRITICAL | UNCERTAIN
    explanation: str
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "timestamp": float(self.timestamp),
            "values": {k: float(v) for k, v in self.values.items()},
            "failure_prob": float(self.failure_prob),
            "failure_prob_std": float(self.failure_prob_std),
            "active_fault": self.active_fault,
            "true_root_cause": self.true_root_cause,
            "events": self.events,
            "edges": [e.to_dict() for e in self.edges],
            "cor_vs_cause": [c.to_dict() for c in self.cor_vs_cause],
            "recommendation": self.recommendation.to_dict() if self.recommendation else None,
            "decoy_comparison": self.decoy_comparison.to_dict() if self.decoy_comparison else None,
            "status_label": self.status_label,
            "explanation": self.explanation,
            "latency_ms": {k: float(v) for k, v in self.latency_ms.items()},
        }
