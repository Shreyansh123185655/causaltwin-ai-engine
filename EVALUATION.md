# SenseFusion Evaluation & Ablation Report

All metrics below were measured directly on held-out simulated factory episodes with ground-truth hidden states and injected sensor failures.

## 1. Classification Accuracy Across Sensor Subsets

| Subset | Accuracy | Reconstructed Target RMSE (σ) |
|---|---:|---:|
| All 4 Sensors Observed | 97.0% | — |
| Missing `camera` | 96.2% | 0.763σ |
| Missing `audio` | 96.2% | 0.728σ |
| Missing `vibration` | 97.0% | 0.667σ |
| Missing `temperature` | 97.2% | 0.287σ |
| Missing `camera` + `audio` | 92.1% | — |
| Missing `camera` + `vibration` | 93.7% | — |
| Missing `camera` + `temperature` | 96.6% | — |
| Missing `audio` + `vibration` | 90.5% | — |
| Missing `audio` + `temperature` | 96.2% | — |
| Missing `vibration` + `temperature` | 97.2% | — |
| Single-Modality Only (`camera`) | 81.6% | — |
| Single-Modality Only (`audio`) | 92.5% | — |
| Single-Modality Only (`vibration`) | 92.7% | — |
| Single-Modality Only (`temperature`) | 66.8% | — |

## 2. Baselines vs. SenseFusion (Under Multi-Failure Stress Episode)

| Method | Stress-Test Accuracy |
|---|---:|
| Zero-Fill + Random Forest | 79.0% |
| Mean-Fill + Random Forest | 80.2% |
| Last-Value-Hold + Random Forest | 79.5% |
| **SenseFusion (Full Pipeline)** | **94.5%** |

Mean per-tick pipeline inference latency: **7.79 ms**.

## 3. Ablation Study

| Variant | All Sensors | Avg 1-Missing | Avg 2-Missing | Camera RMSE (σ) | Vibration RMSE (σ) |
|---|---:|---:|---:|---:|---:|
| `full_sensefusion` | 97.0% | 96.6% | 94.4% | 0.763 | 0.667 |
| `no_modality_dropout` | 98.6% | 94.4% | 79.8% | 1.059 | 1.023 |
| `no_reliability_weighting` | 95.5% | 95.3% | 92.6% | 0.774 | 0.677 |
| `no_temporal_gru` | 92.7% | 89.9% | 83.3% | 0.788 | 0.690 |

## 4. Uncertainty Calibration (95% Prediction Interval)

- **Nominal target**: 95.0%
- **Pre-calibration empirical coverage**: 97.4%
- **Fitted variance temperature**: `0.784`
- **Post-calibration empirical coverage**: **95.0%**

## 5. Failure Detection Latency & False Alarm Rate

- **Clean-data False Alarm Rate (FAR)**: `0.18%`
- **Detection latency by failure mode**:
  - `dropout`: `0` steps
  - `flatline`: `6` steps
  - `noise_flood`: `0` steps
  - `drift`: `41` steps
  - `stuck`: `0` steps
