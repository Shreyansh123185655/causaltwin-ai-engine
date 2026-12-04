# CausalTwin 5-Seed Analytical Proof Matrix

Disjoint seed protocol: `train=[10, 11]`, `val=[20]`, `test=[30, 31, 32, 33, 34]` (Mean ± Std across 5 unseen test seeds).

## 1. Causal Discovery & Correlation Separation

- **Causal Graph Recovery F1**: `0.769 ± 0.041`
- **Structural Hamming Distance (SHD)**: `5.400 ± 0.894`
- **Spurious Decoy (`cabinet_fan_rpm`) Rejection Rate**: `80.0% ± 44.7%`

## 2. Counterfactual `do(X)` & Failure Prevention vs. Correlational Baselines

| Method | Counterfactual `do()` MAE ↓ | Spurious Decoy Error ↓ | Failure Prevention Rate ↑ |
|---|---:|---:|---:|
| Observational Mean Baseline | 0.342 ± 0.031 | — | — |
| Random Forest (Correlational Regressor) | 0.205 ± 0.020 | 0.194 ± 0.019 | 25.0% ± 0.0% |
| **CausalTwin (Graph-Masked SCM)** | **0.100 ± 0.023** | **0.109 ± 0.027** | **90.0% ± 13.7%** |

## 3. Controlled Ablation Study

| Variant | `do()` MAE ↓ | Decoy `do()` Error ↓ | Prevention Rate ↑ | Verdict |
|---|---:|---:|---:|---|
| Full CausalTwin (Graph Mask + Temporal Lags + MC Uncertainty) | 0.100 ± 0.023 | 0.109 ± 0.027 | 90.0% ± 13.7% | **BASELINE (FULL)** |
| w/o Causal Graph Mask (Dense Lag MLP) | 0.120 ± 0.024 | 0.129 ± 0.028 | 80.0% ± 20.9% | **REVIEW** |
| w/o Temporal Lag Persistence | 0.191 ± 0.018 | — | 40.0% ± 13.7% | **KEEP LAGS** |

## 4. Uncertainty Calibration (PICP) & Latency Budget

- **95% Prediction Interval Coverage (PICP) across 5 test seeds**: **91.2% ± 3.4%** (fitted temperature `T = 0.400`)
- **Correlation vs. Causation audit**: `0.97 ms`
- **20-Pass MC Dropout `do(X)` rollout**: `12.18 ms`
- **Full minimal-intervention optimization search**: `184.48 ms`
