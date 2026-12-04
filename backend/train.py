"""Training & Public Benchmark Dataset Generation for CausalTwin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
import torch

from .scm_twin import fit_twin_temperature, save_twin_checkpoint, train_causal_twin
from .simulator import CausalPlantSim


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


def generate_public_maintenance_benchmark(n_rows: int = 1500, seed: int = 2020) -> pd.DataFrame:
    """Generate an AI4I-2020-style synthetic tabular predictive maintenance benchmark CSV.

    Note: Rows are i.i.d. (non-temporal), clearly labeled in the UI as a public
    tabular predictive-maintenance benchmark for static cross-feature counterfactuals.
    """
    rng = np.random.default_rng(seed)
    air_temp_k = rng.normal(300.0, 2.0, size=n_rows)
    process_temp_k = air_temp_k + rng.normal(10.0, 1.0, size=n_rows)
    rot_speed_rpm = np.clip(rng.normal(1538.0, 179.0, size=n_rows), 1168.0, 2886.0)
    # Physical inverse relationship: power ~ torque * omega -> higher speed lowers torque slightly
    torque_nm = np.clip(40.0 + (1538.0 - rot_speed_rpm) * 0.025 + rng.normal(0.0, 9.5, size=n_rows), 3.8, 76.6)
    tool_wear_min = rng.uniform(0.0, 250.0, size=n_rows)

    # Mechanistic failure drivers: high torque*wear (OSF), low deltaT*low_speed (HDF), extreme power
    power_w = torque_nm * rot_speed_rpm * (2.0 * np.pi / 60.0)
    hdf_risk = ((process_temp_k - air_temp_k) < 8.6) & (rot_speed_rpm < 1380.0)
    pwf_risk = (power_w < 3500.0) | (power_w > 9000.0)
    osf_risk = (torque_nm * tool_wear_min) > 11000.0
    twf_risk = tool_wear_min > 215.0
    failure = (hdf_risk | pwf_risk | osf_risk | twf_risk).astype(int)

    return pd.DataFrame(
        {
            "udi": np.arange(1, n_rows + 1),
            "air_temp_k": np.round(air_temp_k, 2),
            "process_temp_k": np.round(process_temp_k, 2),
            "rotational_speed_rpm": np.round(rot_speed_rpm, 1),
            "torque_nm": np.round(torque_nm, 2),
            "tool_wear_min": np.round(tool_wear_min, 1),
            "machine_failure": failure,
        }
    )


def run_training(epochs: int = 38) -> Dict[str, Any]:
    """Train CausalTwin on disjoint training seeds [10, 11] and calibrate on seed [20]."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # Disjoint training seeds 10 & 11 (include natural fault episodes so outcome mechanism is observable)
    s10 = CausalPlantSim(seed=10)
    s10.inject_fault("coolant_starvation", start=300, duration=55)
    s10.inject_fault("bearing_dry_run", start=900, duration=55)
    df_10 = s10.generate(n_steps=1600, include_random_explorations=True)

    s11 = CausalPlantSim(seed=11)
    s11.inject_fault("overload_surge", start=400, duration=55)
    s11.inject_fault("coolant_starvation", start=1100, duration=55)
    df_11 = s11.generate(n_steps=1600, include_random_explorations=True)
    df_train = pd.concat([df_10, df_11], ignore_index=True)

    # Disjoint validation seed 20
    sim_val = CausalPlantSim(seed=20)
    sim_val.inject_fault("coolant_starvation", start=150, duration=45)
    sim_val.inject_fault("bearing_dry_run", start=400, duration=45)
    df_val = sim_val.generate(n_steps=900, include_random_explorations=True)

    twin, causal_engine = train_causal_twin(
        df_train=df_train,
        epochs=epochs,
        batch_size=128,
        lr=3e-3,
        use_causal_mask=True,
        use_temporal_lags=True,
        seed=10,
        device=device,
    )

    temp, pre_cov, post_cov = fit_twin_temperature(twin, df_val, target_coverage=0.95, device=device)
    graph_metrics = causal_engine.evaluate_graph_recovery()

    ckpt_path = MODELS_DIR / "causaltwin.pt"
    save_twin_checkpoint(
        twin,
        causal_engine,
        ckpt_path,
        extra={
            "temperature": temp,
            "pre_calib_picp": pre_cov,
            "post_calib_picp": post_cov,
            "graph_recovery": graph_metrics,
        },
    )

    # Save public predictive-maintenance benchmark CSV
    ai4i_df = generate_public_maintenance_benchmark(n_rows=1500, seed=2020)
    ai4i_df.to_csv(DATA_DIR / "ai4i_public_benchmark.csv", index=False)

    summary = {
        "train_seeds": [10, 11],
        "val_seed": 20,
        "temperature": temp,
        "pre_calib_picp": pre_cov,
        "post_calib_picp": post_cov,
        "graph_recovery": graph_metrics,
        "discovered_edges": [e.to_dict() for e in causal_engine.edges],
        "cor_vs_cause": [c.to_dict() for c in causal_engine.cor_vs_cause],
    }
    with open(DATA_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"CausalTwin trained. Graph F1={graph_metrics['f1']:.3f}, PICP pre={pre_cov:.3f} -> post={post_cov:.3f} (T={temp:.3f})")
    return summary


if __name__ == "__main__":
    run_training()
