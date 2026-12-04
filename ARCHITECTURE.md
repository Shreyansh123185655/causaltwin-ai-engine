# SenseFusion Architecture

## System Pipeline

```text
+---------------+     +----------------+     +-----------------------+     +------------------+
|  FactorySim   | --> | HealthMonitor  | --> | ReliabilityEstimator  | --> |  SenseFusionNet  |
|  (4 Streams)  |     |  (6 Checks +   |     | (EWMA + Isotonic +    |     | (Encoders +      |
|               |     |   Cross-Modal) |     |  10-Step Hysteresis)  |     |  Rel Attention + |
+---------------+     +----------------+     +-----------------------+     |  20-Step GRU +   |
                             ^                                             |  Hetero Decoders)|
                             | ProvenanceGuard                             +------------------+
                             | (blocks INFERRED)                                    |
                             |                                                      v
+---------------+     +----------------+     +-----------------------+     +------------------+
|  Streamlit +  | <-- | Recalibration  | <-- |    ProvenanceGuard    | <-- | UncertaintyEngine|
| Plotly UI     |     |    Manager     |     |  (OBSERVED/INFERRED + |     | (20x MC Dropout +|
| (Solid/Dashed)|     | (Probation +   |     |   Action Gating)      |     |  Temp Scaling +  |
+---------------+     |  Self-Audit)   |     +-----------------------+     |  UNCERTAIN Rule) |
                      +----------------+                                   +------------------+
```

## Key Design Decisions

1. **Non-Trivial Shared Latent Physics (`backend/simulator.py`)**:
   A 5-state Markov chain (`idle`, `normal_load`, `heavy_load`, `fault_bearing`, `jam`, dwell 20–60 steps) drives coupled latent factors (`speed`, `load`, `bearing_impulse`, `jam_strain`, `thermal_inertia`). No single modality separates all 5 states alone, while any 2+ modalities overlap cleanly to enable cross-modal reconstruction.

2. **Six-Layer Health Monitor (`backend/health.py`)**:
   - Presence (NaN/packet dropout)
   - Rolling flatline variance
   - Z-score out-of-range check
   - First-difference high-frequency noise ratio (SNR collapse)
   - Two-sided CUSUM drift on cross-modal residuals
   - Cross-modal disagreement residual (catches `stuck` and `adversarial_lie` sensors that look internally valid!)

3. **Calibrated Reliability & Hysteresis (`backend/reliability.py`)**:
   Maps check severities and cross-modal residuals through Isotonic Regression calibrated against empirical usefulness, smoothed via EWMA (`alpha=0.3`), with a 10-step healthy streak hysteresis before restoring full trust.

4. **Reliability-Weighted Fusion & Masked Reconstruction (`backend/fusion.py`)**:
   Per-modality encoders (`D -> 32 -> 16`) interpolate smoothly toward learned `missing_token` embeddings when reliability drops, feed reliability-biased attention (`logit + log(r)`), pass through a 20-step GRU for temporal context, and decode heteroscedastic `(mean, log_var)` trained with modality dropout (`p=0.30`) and Gaussian NLL computed *only* on masked-but-available targets.

5. **Uncertainty Decomposition & Honest Refusal (`backend/uncertainty.py`)**:
   20 MC Dropout passes decompose variance into `aleatoric + epistemic`, rescaled by fitted temperature `T` to hit empirical 95% interval coverage. Normalized Shannon entropy `> 0.60` triggers an explicit `UNCERTAIN` refusal.

6. **Architectural Honesty via `ProvenanceGuard` (`backend/schema.py`, `backend/fusion.py`)**:
   - `ModalityReading` and `HealthMonitor.assess` raise `ProvenanceViolationError` on `INFERRED` inputs.
   - `RecalibrationManager.push_verified_observation` rejects `INFERRED` values from entering the replay buffer.
   - Downstream policy gating (`ProvenanceGuard.policy`) locks `emergency_stop` unless core sensors are `OBSERVED` and non-`UNCERTAIN`, while permitting `flag_for_inspection` on high-confidence (`> 0.70`) inferred estimates.

7. **Self-Auditing Sensor Recovery (`backend/recalibration.py`)**:
   On `MISSING/DEGRADED -> OK`, runs an accelerated probation ramp, grades its own outage predictions (`RMSE`, `interval_coverage`, `worst_feature`), compensates return drift via a 15-step median residual offset, blends the UI trace over 5 steps, and persists audits/events to SQLite (`backend/db.py`).
