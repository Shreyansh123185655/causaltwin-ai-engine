# SenseFusion — AI for Missing-Sensor Intelligence

> *Most systems say "Sensor offline" and stop—or worse, quietly impute guesses and pretend they are facts. **SenseFusion** keeps reasoning across missing or corrupted modalities, quantifies its own uncertainty, enforces strict `OBSERVED` vs `INFERRED` provenance at the code boundary, refuses to guess when entropy is high, and audits its own predictions when sensors return.*

---

## Problem & Core Principle

Real-world AI systems face frequent sensor failures: cameras block out, microphones flood with noise, vibration IMUs flatline or disconnect, and thermal sensors drift.

SenseFusion monitors a 5-state industrial motor & conveyor system (`idle`, `normal_load`, `heavy_load`, `fault_bearing`, `jam`) across 4 coupled modalities (`camera`, `audio`, `vibration`, `temperature`) plus temporal history (`20-step GRU`):

| Tag | Visual Encoding | Code Boundary (`ProvenanceGuard`) |
|---|---|---|
| `OBSERVED` | **Solid** telemetry line | Permitted in `HealthMonitor`, replay buffer, and `emergency_stop` actuation |
| `INFERRED` | **Dashed** line + **95% confidence band** + **hatched background** | Blocked from `HealthMonitor` and replay buffer (`ProvenanceViolationError`) |
| `UNCERTAIN` | Slate refusal card (`entropy > 0.60`) | Locks safety-critical actions instead of bluffing |

---

## Quickstart

```bash
cd sensefusion
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train & calibrate (already pre-trained in models/sensefusion.pt)
python -m backend.train

# 2. Run benchmark, baseline & ablation suite (outputs EVALUATION.md)
python -m backend.evaluate

# 3. Run unit & integration tests
pytest -v

# 4. Launch FastAPI (port 8000) + Streamlit Dashboard (port 8501)
./run.sh
```

Or via Docker Compose:
```bash
docker compose up --build
```

---

## Repository Layout

```text
sensefusion/
├── backend/
│   ├── schema.py          # Frozen dataclasses & Provenance enum
│   ├── simulator.py       # Coupled 5-state Markov factory sim + 6 failure injectors
│   ├── health.py          # 6-layer HealthMonitor (NaN, flatline, range, noise, CUSUM, cross-modal)
│   ├── reliability.py     # Isotonic-calibrated continuous trust + EWMA + 10-step hysteresis
│   ├── fusion.py          # SenseFusionNet (encoders, reliability attention, GRU, decoders) + ProvenanceGuard
│   ├── uncertainty.py     # 20x MC Dropout + heteroscedastic variance + temp scaling + UNCERTAIN rule
│   ├── recalibration.py   # Probation ramp, outage self-audit, bias offset, verified replay
│   ├── db.py              # SQLAlchemy store (SQLite default / PostgreSQL via DATABASE_URL)
│   ├── engine.py          # Thread-safe real-time pipeline orchestrator
│   ├── main.py            # FastAPI WebSocket (/stream) + REST (/fail, /restore, /scenario, /audit, /metrics)
│   ├── train.py           # Training + calibration pipeline
│   └── evaluate.py        # Baselines, ablations, latency & detection benchmarks
├── frontend/
│   └── app.py             # Dark-theme Streamlit + Plotly dashboard
├── models/                # Pre-trained weights (sensefusion.pt) & calibration artifacts
├── data/                  # Evaluation JSON, training summary, SQLite event DB
├── tests/                 # Pytest unit + FastAPI integration tests
├── ARCHITECTURE.md        # System diagram & technical design decisions
├── EVALUATION.md          # Measured accuracies, baselines, ablations & coverage
├── PITCH_AND_QA.md        # 3-min demo script, 8-slide deck outline & 15 judge Q&As
├── Dockerfile
├── docker-compose.yml
└── run.sh
```

---

## Verified Highlights (see `EVALUATION.md`)

- **Stress-test state accuracy under compound failures**: **94.5%** vs **80.2%** (Mean-Fill + RF), **79.5%** (Last-Value-Hold + RF), and **79.0%** (Zero-Fill + RF).
- **Calibrated 95% uncertainty intervals**: Temperature scaling (`T = 0.784`) calibrates empirical coverage on held-out outages to **95.0%**.
- **Low clean-data false alarm rate**: **0.18%** FAR with **0-step** detection on `dropout`, `noise_flood`, and `stuck`, and **6-step** detection on `flatline`.
- **Real-time latency**: **7.79 ms** mean per-tick inference latency (and ~15–25 ms full pipeline with 20 MC Dropout passes), easily supporting 5 Hz streaming.
