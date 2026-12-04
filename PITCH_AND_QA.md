# SenseFusion — Hackathon Pitch, Demo Script & Judge Q&A

## 1. Human Story & One-Line Pitch
- **One-liner**: *SenseFusion doesn't just fill in missing sensors — it tells you what it observed, what it guessed, how sure it is, and grades its own guesses when the sensor comes back.*
- **Persona**: Meet **Ravi**, a night-shift plant technician overseeing a high-speed conveyor motor. When grease splatters the optical camera or a forklift drowns out the microphone, conventional dashboards either flash `"Sensor Offline"` and go blind, or silently impute values and trigger false emergency stops. SenseFusion keeps Ravi operating safely without ever lying about what is real.

## 2. 8-Slide Pitch Deck Outline
1. **Title**: SenseFusion — Honest AI for Missing-Sensor Intelligence.
2. **The Problem**: Real sensors drop packets, freeze, drift, and flood with noise. Silent imputation is dangerous; naive "Sensor Offline" halts operations.
3. **The Core Insight (Honesty Contract)**: Every datum carries `OBSERVED` vs `INFERRED` provenance enforced at the schema and code level (`ProvenanceGuard`).
4. **System Architecture**: 4 modalities -> 6-layer Health Monitor -> Isotonic Reliability -> Reliability-Weighted Attention + GRU -> MC Dropout + Heteroscedastic Uncertainty -> Recalibration Audit.
5. **Live Demo**: Camera blackout -> dashed trace + 95% band -> Compound mic noise + vib loss -> `UNCERTAIN` & `emergency_stop LOCKED` -> Sensor returns -> Self-Audit card!
6. **Analytical Proof**: Baselines (`Zero-Fill`, `Mean-Fill`, `Last-Value-Hold`) vs SenseFusion, Ablations (`No Dropout`, `No Reliability`, `No Temporal GRU`), and 95% Calibration Proof.
7. **Real-World Deployment**: FastAPI WebSocket + SQLite/Postgres event store + Docker Compose + pluggable live hardware ingestion.
8. **Honest Limits & Roadmap**: Simultaneous loss of all informative modalities degrades gracefully to `UNCERTAIN`; next step is live RTSP/webcam + MEMS IMU edge deployment.

## 3. 3-Minute Timed Demo Script
- **0:00–0:20 (Hook)**: "Most industrial AI says 'Camera offline' and stops—or worse, guesses quietly. SenseFusion keeps thinking, and tells you every time it's guessing."
- **0:20–0:50 (Baseline)**: Point to 4 green `OK` cards (`OBSERVED`), solid Plotly traces, `normal_load` high confidence, `Emergency Stop: UNLOCKED`.
- **0:50–1:30 (Scenario 1 — Camera Blackout)**: Click **1️⃣ Camera Blackout**. Card turns red `MISSING`, camera trace turns **dashed amber** with a **hatched `INFERRED` region** and 95% confidence band. Banner updates: `3 OBSERVED + 1 INFERRED`. State stays accurate using audio, vibration, and temporal history.
- **1:30–2:00 (Scenario 2 — Compound Failure & Honest Refusal)**: Click **2️⃣ Mic Noise + Vib Loss**. Audio flips `DEGRADED`, vibration flips `MISSING`. Entropy crosses `0.60` -> system outputs **`UNCERTAIN`** instead of bluffing, and **`Emergency Stop: LOCKED (requires observed data)`**.
- **2:00–2:30 (Recovery & Self-Audit)**: Click **Restore Sensor** (or wait for scenario recovery). Probation badge appears, trust ramps up, and the green **Recalibration Audit Card** pops up grading SenseFusion's own outage guesses (`RMSE` and `% within 95% band`).
- **2:30–3:00 (Numbers Tab)**: Switch to **Benchmarks, Ablations & Calibration** tab. Show SenseFusion beating Zero/Mean/Last-Value baselines, ablations proving every component matters, and 95% empirical coverage.

## 4. 15 Tough Judge Questions & Crisp Answers
1. **Why not just impute missing values with an autoencoder or mean-fill?** Mean-fill collapses to the dataset average and destroys state separation; naive autoencoders treat imputed values as real ground truth. SenseFusion uses reliability-weighted attention + temporal GRU + strict `ProvenanceGuard` so downstream safety actions never mistake guesses for observations.
2. **How do you prevent self-confirming feedback loops?** `ModalityReading` and `HealthMonitor.assess` raise `ProvenanceViolationError` if `Provenance.INFERRED` ever enters health checking or the replay buffer.
3. **What happens if a sensor lies plausibly instead of outputting NaN?** Scenario 4 (`adversarial_cam_lie`) demonstrates our cross-modal disagreement check: `SenseFusionNet.predict_cross_modal` predicts expected camera features from audio/vibration/temp and flags the contradiction.
4. **How do you separate aleatoric vs epistemic uncertainty?** Aleatoric variance comes from the heteroscedastic decoder `exp(log_var)` (world/sensor noise); epistemic variance comes from variance across 20 MC Dropout stochastic forward passes (model uncertainty).
5. **Are your 95% bands actually calibrated?** Yes — `UncertaintyEngine.fit_temperature` rescales total variance on held-out outage episodes so empirical coverage matches nominal 95%.
6. **Why does reliability use hysteresis?** Without hysteresis, noisy boundary crossings flicker trust on and off. A 10-step healthy streak ensures stability, while probation still ramps faster if readings agree with prior cross-modal inference.
7. **Why did you use a 20-step GRU on top of attention?** Physical machine states have inertia and transitions (e.g., `heavy_load` heating up before a `jam`). Our ablation shows removing the temporal GRU degrades reconstruction RMSE and multi-sensor outage accuracy.
8. **Can a single sensor solve your simulator trivially?** No — we deliberately coupled shared latent factors with sensor-specific overlap and verified single-modality-only accuracies in `EVALUATION.md`.
9. **When does the system refuse to answer?** Whenever normalized Shannon entropy exceeds `0.60`, it emits `UNCERTAIN` and locks safety-critical actuators like `emergency_stop`.
10. **What if the sensor comes back with a calibration drift offset?** `RecalibrationManager` collects a 15-step overlap median residual against cross-modal predictions and applies a bias offset while logging a `BIAS_COMPENSATED` event.
11. **What is the per-tick latency? Can it run in real time?** Under ~15–25 ms per tick on CPU including 20 MC Dropout passes — well within a 5 Hz (200 ms) industrial control budget.
12. **How is the data persisted?** All failure injections, recovery events, and self-audits are persisted via SQLAlchemy (`backend/db.py`) to SQLite locally or PostgreSQL via `DATABASE_URL`.
13. **How would you connect real hardware sensors?** Replace `FactorySim.step_live()` with an edge adapter feeding `ModalityReading` (OpenCV optical flow for camera, PyAudio/librosa RMS & centroid for mic, MEMS IMU FFT/kurtosis for vibration).
14. **Where does your system fail?** If 3+ informative modalities fail simultaneously during a sudden unannounced state transition, entropy spikes and SenseFusion enters `UNCERTAIN` — by design, preferring safe refusal over confident hallucination.
15. **What is the most novel engineering piece?** Enforcing epistemic honesty at the **type/API boundary** (`ProvenanceGuard` + action gating + post-outage self-auditing) rather than treating uncertainty as just a pretty chart.
