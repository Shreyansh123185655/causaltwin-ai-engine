# CausalTwin — 3-Minute Demo Script & Judge Q&A

## One-Line Pitch
> *CausalTwin discovers the live causal graph of a failing machine, rejects spurious correlated symptoms, simulates `do(X = x)` interventions with 95% uncertainty bands, and recommends the smallest fix that actually prevents failure.*

## 3-Minute Timed Demo
1. **0:00–0:30 (The Correlation Trap)**: Show the live Causal Graph and point out `cabinet_fan_rpm` (high observational correlation with failure, yet downstream symptom) vs. true causal levers `coolant_flow` and `lubrication_rate`.
2. **0:30–1:15 (Inject `Spurious Fan Trap`)**: Click **🎭 Spurious Fan Trap** in the sidebar. Failure probability spikes above 70%, and `EXHAUST_FAN_SURGE` fires in the event feed. Point to the **orange Decoy Card**: changing `cabinet_fan_rpm` gives ~0% improvement. Point to the **green Recommendation Card**: boosting `coolant_flow` cuts risk below 25%.
3. **1:15–2:00 (Interactive `What-If do(X)` Tab)**: Simulate `do(cabinet_fan_rpm -25%)` → flat failure curve. Simulate `do(coolant_flow +60%)` → failure probability plunges along the 15-step rollout with a shaded 95% confidence band. Click **⚡ Apply Recommended do()** to watch the live twin recover!
4. **2:00–2:30 (Judge "Break It" Challenge)**: Let a judge inject a fault and test any intervention against the true ground-truth SCM oracle on the live scoreboard.
5. **2:30–3:00 (5-Seed Proof Matrix & Public Benchmark)**: Open the **5-Seed Proof Matrix & Ablations** tab showing Mean ± Std across 5 disjoint test seeds, ablations proving the causal mask and temporal lags earn their keep, and calibrated 95% PICP.

## Top Judge Q&As
1. **How is this different from SHAP or feature importance?** SHAP explains observational predictions; it still ranks `cabinet_fan_rpm` near the top because `core_temp` drives it. CausalTwin uses directed lag-1 SCM masking + graph mutilation (`do(X=x)`), predicting ~0 effect when intervening on downstream symptoms.
2. **How do you prevent data leakage in benchmarks?** Disjoint seeds: `train=[10, 11]`, `val=[20]`, `test=[30, 31, 32, 33, 34]`. All numbers in the UI are loaded directly from `data/benchmark_results.json`.
3. **What about the Public Benchmark tab?** It uses the AI4I-2020 synthetic tabular predictive-maintenance schema (i.i.d. rows) and explicitly notes in the UI that it tests static cross-feature counterfactuals rather than temporal dynamics.
