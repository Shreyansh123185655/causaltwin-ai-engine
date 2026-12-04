"""Shared frozen schemas and provenance types for SenseFusion.

Every downstream component imports these types to enforce strict separation
between directly observed sensor measurements and AI-inferred estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np


class Provenance(str, Enum):
    """Origin classification for every datum emitted by SenseFusion."""

    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    UNAVAILABLE = "UNAVAILABLE"


class ModalityState(str, Enum):
    """Operational health state of a physical sensor stream."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    MISSING = "MISSING"


class MachineState(str, Enum):
    """Hidden operational states of the monitored motor & conveyor system."""

    IDLE = "idle"
    NORMAL_LOAD = "normal_load"
    HEAVY_LOAD = "heavy_load"
    FAULT_BEARING = "fault_bearing"
    JAM = "jam"


MACHINE_STATES: List[str] = [s.value for s in MachineState]
UNCERTAIN_LABEL: str = "UNCERTAIN"

MODALITY_FEATURES: Dict[str, List[str]] = {
    "camera": ["motion_energy", "brightness", "object_present", "blur"],
    "audio": ["rms", "spectral_centroid", "band_low", "band_high"],
    "vibration": ["accel_rms", "dom_freq", "kurtosis", "crest_factor"],
    "temperature": ["temp_c"],
}

MODALITIES: List[str] = list(MODALITY_FEATURES.keys())


class ProvenanceViolationError(RuntimeError):
    """Raised whenever INFERRED data attempts to enter an OBSERVED-only boundary."""


@dataclass
class TaggedValue:
    """Value annotated with strict provenance, uncertainty bounds, and sources."""

    value: Any
    provenance: Provenance
    confidence: float
    sources: List[str] = field(default_factory=list)
    lower: Optional[Any] = None
    upper: Optional[Any] = None
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize TaggedValue to JSON-compatible dictionary."""
        def _conv(x: Any) -> Any:
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            return x

        return {
            "value": _conv(self.value),
            "provenance": self.provenance.value,
            "confidence": float(self.confidence),
            "sources": list(self.sources),
            "lower": _conv(self.lower),
            "upper": _conv(self.upper),
            "timestamp": float(self.timestamp),
        }


@dataclass
class ModalityReading:
    """Raw reading from one physical sensor modality at a single tick."""

    name: str
    features: np.ndarray
    timestamp: float
    status: ModalityState = ModalityState.OK
    provenance: Provenance = Provenance.OBSERVED

    def __post_init__(self) -> None:
        if self.provenance == Provenance.INFERRED:
            raise ProvenanceViolationError(
                f"ModalityReading '{self.name}' cannot carry INFERRED provenance as raw input."
            )
        self.features = np.asarray(self.features, dtype=np.float32)


@dataclass
class ModalityStatus:
    """Health assessment and trust metadata for one modality."""

    name: str
    state: ModalityState
    reliability: float
    reason: str
    severities: Dict[str, float] = field(default_factory=dict)
    on_probation: bool = False
    probation_progress: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ModalityStatus to JSON-compatible dictionary."""
        return {
            "name": self.name,
            "state": self.state.value,
            "reliability": float(self.reliability),
            "reason": self.reason,
            "severities": {k: float(v) for k, v in self.severities.items()},
            "on_probation": bool(self.on_probation),
            "probation_progress": float(self.probation_progress),
        }


@dataclass
class ReconstructedModality:
    """Reconstructed feature vector with uncertainty decomposition and provenance."""

    values: Dict[str, float]
    lower: Dict[str, float]
    upper: Dict[str, float]
    std: Dict[str, float]
    aleatoric_var: Dict[str, float]
    epistemic_var: Dict[str, float]
    provenance: Provenance
    sources: List[str]
    confidence: float
    observed_values: Optional[Dict[str, Optional[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ReconstructedModality to JSON-compatible dictionary."""
        return {
            "values": {k: float(v) for k, v in self.values.items()},
            "lower": {k: float(v) for k, v in self.lower.items()},
            "upper": {k: float(v) for k, v in self.upper.items()},
            "std": {k: float(v) for k, v in self.std.items()},
            "aleatoric_var": {k: float(v) for k, v in self.aleatoric_var.items()},
            "epistemic_var": {k: float(v) for k, v in self.epistemic_var.items()},
            "provenance": self.provenance.value,
            "sources": list(self.sources),
            "confidence": float(self.confidence),
            "observed_values": (
                {
                    k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
                    for k, v in self.observed_values.items()
                }
                if self.observed_values is not None
                else None
            ),
        }


@dataclass
class FusedState:
    """Complete system output emitted per tick over WebSocket and REST."""

    timestamp: float
    step: int
    state_probs: Dict[str, float]
    state_label: str
    entropy: float
    per_modality: Dict[str, ModalityStatus]
    reconstructed: Dict[str, Dict[str, Any]]
    provenance_summary: Dict[str, Any] = field(default_factory=dict)
    action_gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    narrative: str = ""
    true_state: Optional[str] = None
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize FusedState to JSON-compatible dictionary."""
        return {
            "timestamp": float(self.timestamp),
            "step": int(self.step),
            "state_probs": {k: float(v) for k, v in self.state_probs.items()},
            "state_label": self.state_label,
            "entropy": float(self.entropy),
            "per_modality": {k: v.to_dict() for k, v in self.per_modality.items()},
            "reconstructed": self.reconstructed,
            "provenance_summary": self.provenance_summary,
            "action_gates": self.action_gates,
            "narrative": self.narrative,
            "true_state": self.true_state,
            "latency_ms": {k: float(v) for k, v in self.latency_ms.items()},
        }
