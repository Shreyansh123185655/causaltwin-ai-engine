"""Training pipeline for SenseFusionNet, HealthMonitor, ReliabilityEstimator, and Temperature Scaling."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict
import torch

from .fusion import evaluate_subsets, save_checkpoint, train_fusion_model
from .health import HealthMonitor
from .reliability import ReliabilityEstimator
from .simulator import FactorySim
from .uncertainty import UncertaintyEngine


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


def build_failure_validation_df(seed: int = 102, n_steps: int = 1800):
    sim = FactorySim(seed=seed)
    sim.inject_failure("camera", "dropout", start=120, duration=70)
    sim.inject_failure("audio", "noise_flood", start=240, duration=70, severity=0.45)
    sim.inject_failure("audio", "noise_flood", start=360, duration=70, severity=0.85)
    sim.inject_failure("audio", "noise_flood", start=480, duration=70, severity=1.35)
    sim.inject_failure("vibration", "flatline", start=600, duration=70)
    sim.inject_failure("vibration", "noise_flood", start=720, duration=70, severity=0.60)
    sim.inject_failure("temperature", "drift", start=840, duration=110, severity=0.75)
    sim.inject_failure("temperature", "drift", start=1020, duration=110, severity=1.30)
    sim.inject_failure("camera", "stuck", start=1200, duration=80)
    sim.inject_failure("audio", "adversarial_lie", start=1340, duration=80)
    sim.inject_failure("vibration", "dropout", start=1480, duration=80)
    return sim.generate(n_steps=n_steps)


def run_training(epochs: int = 24, n_train_steps: int = 6000) -> Dict[str, Any]:
    """Train full SenseFusion artifacts and persist model + calibration metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print("[1/5] Generating training, validation, and calibration datasets...")
    sim_train = FactorySim(seed=42)
    df_train = sim_train.generate(n_steps=n_train_steps)
    df_train.to_csv(DATA_DIR / "factory_train_sample.csv", index=False)

    sim_val = FactorySim(seed=99)
    df_val = sim_val.generate(n_steps=1800)

    df_fail_val = build_failure_validation_df(seed=102, n_steps=1800)

    print("[2/5] Training SenseFusionNet with modality dropout & heteroscedastic NLL...")
    model, history = train_fusion_model(
        df_train=df_train,
        df_val=df_val,
        epochs=epochs,
        batch_size=128,
        lr=2e-3,
        seq_len=20,
        dropout_prob=0.30,
        use_modality_dropout=True,
        use_reliability_weighting=True,
        use_temporal=True,
        seed=42,
        device=device,
    )

    print("[3/5] Fitting HealthMonitor reference stats & ReliabilityEstimator isotonic calibration...")
    health = HealthMonitor(window_size=30)
    health.fit_reference(df_train)

    reliability = ReliabilityEstimator(alpha=0.3, hysteresis_steps=10)
    calib_curve = reliability.fit_calibration(df_fail_val, health_monitor=HealthMonitor(window_size=30))
    health.reset()

    print("[4/5] Calibrating UncertaintyEngine variance temperature on held-out outages...")
    uncertainty = UncertaintyEngine(entropy_threshold=0.60)
    temp = uncertainty.fit_temperature(model, df_val, n_passes=16, target_coverage=0.95, device=device)
    cov_report = uncertainty.coverage_report()

    print(f"      Fitted temperature = {temp:.3f}, pre-cov={cov_report['pre_calibration_empirical']:.3f}, post-cov={cov_report['post_calibration_empirical']:.3f}")

    print("[5/5] Evaluating subset performance and saving checkpoint + artifacts...")
    subset_metrics = evaluate_subsets(model, df_val, seq_len=20, device=device)

    ckpt_path = MODELS_DIR / "sensefusion.pt"
    save_checkpoint(
        model,
        ckpt_path,
        extra={
            "temperature": temp,
            "coverage_report": cov_report,
            "history": history,
            "subset_metrics": subset_metrics,
        },
    )

    artifacts_path = MODELS_DIR / "artifacts.pkl"
    with open(artifacts_path, "wb") as f:
        pickle.dump(
            {
                "health_ref_mean": health.ref_mean,
                "health_ref_std": health.ref_std,
                "health_ref_diff_std": health.ref_diff_std,
                "health_ref_q05": health.ref_q05,
                "health_ref_q95": health.ref_q95,
                "reliability_calibrator": reliability.calibrator,
                "calib_raw": reliability.calib_raw,
                "calib_emp": reliability.calib_emp,
                "calib_curve": calib_curve,
                "temperature": temp,
                "coverage_report": cov_report,
            },
            f,
        )

    summary = {
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1] if history["val_acc"] else None,
        "temperature": temp,
        "coverage_report": cov_report,
        "subset_metrics": subset_metrics,
        "calib_curve": calib_curve,
    }
    with open(DATA_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Training complete! Saved checkpoint to", ckpt_path)
    return summary


if __name__ == "__main__":
    run_training()
