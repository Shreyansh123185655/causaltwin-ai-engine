---
title: CausalTwin AI Engine
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# CausalTwin — AI That Discovers Why a System Is Failing

> *Most ML models predict **what** might fail, not **why**—confusing downstream symptoms with root causes. **CausalTwin** continuously learns a directed Structural Causal Model (SCM), separates observational correlation from interventional causality (`do(X = x)`), simulates 15-step "what-if" counterfactual trajectories with 95% confidence bands, and recommends the smallest intervention that actually prevents failure.*

---

## Key Capabilities

1. **Dynamic Causal Discovery (`backend/causal_discovery.py`)**:
   Learns sparse lag-1 structural causal edges with bootstrap confidence intervals and performs graph-mutilated path analysis (`total_causal_effect_on_risk`) to separate **Root Causes / Mediators** from **Downstream Symptoms** (e.g., `cabinet_fan_rpm` correlates strongly with failure, yet has ~0 interventional effect).
2. **Graph-Masked Structural Causal Twin (`backend/scm_twin.py`)**:
   Each variable's neural mechanism is masked strictly by its discovered causal parents `Pa(X_i)`. Under `do(X_k = x)`, incoming edges to `X_k` are mutilated and 20-pass MC Dropout rolls forward calibrated 95% counterfactual uncertainty bands.
3. **Minimal-Intervention Optimizer (`backend/recommender.py`)**:
   Finds the lowest-cost actionable change (`coolant_flow`, `conveyor_speed`, `lubrication_rate`) that lowers predicted failure probability below safe thresholds, explicitly contrasted against the spurious decoy variable.
4. **Judge "Break It" Challenge & 5-Seed Proof Matrix (`backend/benchmark_suite.py`)**:
   Evaluated strictly across disjoint seeds (`train=[10, 11]`, `val=[20]`, `test=[30, 31, 32, 33, 34]`) with Mean ± Std metrics loaded directly from `data/benchmark_results.json`.
5. **Public Tabular Benchmark Replay (`data/ai4i_public_benchmark.csv`)**:
   Includes a 1,500-row AI4I-2020-schema synthetic tabular benchmark tab (explicitly labeled as i.i.d. / non-temporal cross-feature counterfactual replay).

---

## Quickstart

```bash
cd causaltwin
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train & calibrate (pre-trained weights included in models/causaltwin.pt)
python -m backend.train

# 2. Run 5-seed analytical proof matrix & ablations
python -m backend.benchmark_suite

# 3. Run unit & FastAPI integration tests
pytest -v

# 4. Launch FastAPI (port 8000) + Dark-Theme Dashboard (port 8501, or PORT=7860)
./run.sh
```

Or via Docker:
```bash
docker compose up --build
```
*(Note on Hugging Face Spaces free tier: cold starts after sleep may take 20–40 seconds while the container wakes.)*

---

## Verified 5-Seed Benchmark Highlights (see `BENCHMARKS.md`)

| Metric | Measured (5 Test Seeds Mean ± Std) |
|---|---|
| Causal Graph Recovery F1 | `0.769 ± 0.041` |
| Spurious Decoy Rejection Rate | `80.0% ± 44.7%` |
| Counterfactual `do()` MAE: CausalTwin vs. RF (Correlational) vs. Obs Mean | **`0.100 ± 0.023`** vs. `0.205 ± 0.020` vs. `0.342 ± 0.031` |
| Failure Prevention Rate on SCM Oracle: CausalTwin vs. RF (Correlational) | **`90.0% ± 13.7%`** vs. `25.0% ± 0.0%` |
| 95% Interval Coverage (PICP) | `91.2% ± 3.4%` |
| 20-Pass MC Dropout `do(X)` Latency | `12.18 ms` (`0.97 ms` correlation-vs-causation audit) |
