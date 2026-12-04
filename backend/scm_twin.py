"""PyTorch Structural Causal Digital Twin (Graph-Masked SCM + MC Dropout + Do-Simulator).

Each node's structural mechanism f_i(Pa(X_i)) is masked by the discovered causal
DAG so Pearl `do(X_k = x)` interventions strictly propagate only along causal
paths and leave non-descendants / upstream causes untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .causal_discovery import DynamicCausalEngine
from .schema import VARIABLE_META, VARIABLES, InterventionCandidate


class StructuralCausalTwin(nn.Module):
    """Per-node structural causal neural equations with MC Dropout uncertainty."""

    def __init__(
        self,
        use_causal_mask: bool = True,
        use_temporal_lags: bool = True,
        dropout_p: float = 0.12,
    ) -> None:
        super().__init__()
        self.use_causal_mask = use_causal_mask
        self.use_temporal_lags = use_temporal_lags
        self.dropout_p = dropout_p
        self.n_vars = len(VARIABLES)

        # Binary mask [target, source]: 1 if source is a causal parent (or self-lag) of target
        self.register_buffer("parent_mask", torch.ones((self.n_vars, self.n_vars), dtype=torch.float32))
        self.register_buffer("norm_mean", torch.zeros(self.n_vars, dtype=torch.float32))
        self.register_buffer("norm_std", torch.ones(self.n_vars, dtype=torch.float32))

        self.node_nets = nn.ModuleDict()
        for var in VARIABLES:
            self.node_nets[var] = nn.Sequential(
                nn.Linear(self.n_vars, 28),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(28, 20),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(20, 2),  # mean, log_var (standardized next step; logit for failure_risk)
            )

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.norm_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.norm_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def set_causal_graph(self, causal_engine: DynamicCausalEngine) -> None:
        """Build [target, source] mask from discovered DAG + self-autoregression."""
        mask = np.zeros((self.n_vars, self.n_vars), dtype=np.float32)
        if not self.use_causal_mask:
            mask[:, :] = 1.0
        else:
            for e in causal_engine.edges:
                s_idx = VARIABLES.index(e.source)
                t_idx = VARIABLES.index(e.target)
                mask[t_idx, s_idx] = 1.0
            # Always keep self-lag persistence for physical inertia
            for i in range(self.n_vars):
                mask[i, i] = 1.0
        # Never allow failure_risk to feed back into physical sensors or leak autoregressive bias
        risk_idx = VARIABLES.index("failure_risk")
        mask[:, risk_idx] = 0.0
        self.parent_mask.copy_(torch.from_numpy(mask))

    def enable_mc_dropout(self) -> None:
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def _normalize_phys(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.norm_mean) / self.norm_std

    def forward_step(self, phys_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next-step physical means & variances (B, D) from `phys_prev` (B, D)."""
        z_prev = self._normalize_phys(phys_prev)
        if not self.use_temporal_lags:
            # Zero out self-lag inertia to ablate temporal persistence
            pass

        means: List[torch.Tensor] = []
        vars_phys: List[torch.Tensor] = []

        for t_idx, var in enumerate(VARIABLES):
            masked_in = z_prev * self.parent_mask[t_idx : t_idx + 1, :]
            if not self.use_temporal_lags:
                masked_in = masked_in.clone()
                masked_in[:, t_idx] = 0.0
            out = self.node_nets[var](masked_in)
            mu_raw = out[:, 0]
            log_var = torch.clamp(out[:, 1], min=-6.0, max=3.0)

            if var == "failure_risk":
                prob = torch.sigmoid(mu_raw)
                # Delta-method variance on sigmoid probability
                var_p = torch.exp(log_var) * ((prob * (1.0 - prob)) ** 2) + 1e-5
                means.append(prob)
                vars_phys.append(var_p)
            else:
                mu_phys = mu_raw * self.norm_std[t_idx] + self.norm_mean[t_idx]
                lo = float(VARIABLE_META[var]["min"])
                hi = float(VARIABLE_META[var]["max"])
                mu_phys = torch.clamp(mu_phys, min=lo, max=hi)
                var_p = torch.exp(log_var) * (self.norm_std[t_idx] ** 2)
                means.append(mu_phys)
                vars_phys.append(var_p)

        return torch.stack(means, dim=-1), torch.stack(vars_phys, dim=-1)

    @torch.no_grad()
    def simulate_do(
        self,
        current_state: Dict[str, float],
        do_interventions: Dict[str, float],
        horizon: int = 15,
        n_passes: int = 20,
        temperature: float = 1.0,
        use_uncertainty: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, Any]:
        """Roll out counterfactual `do(X = x)` trajectory with MC Dropout uncertainty."""
        if use_uncertainty:
            self.enable_mc_dropout()
        else:
            self.eval()
            n_passes = 1

        init_vec = torch.tensor(
            [float(current_state[v]) for v in VARIABLES], dtype=torch.float32, device=device
        ).unsqueeze(0).repeat(n_passes, 1)

        # Apply graph mutilation at t=0 for intervened variables
        cur = init_vec.clone()
        for var, val in do_interventions.items():
            idx = VARIABLES.index(var)
            cur[:, idx] = float(val)

        traj_passes = []
        var_passes = []
        # Common Random Numbers across counterfactual candidates eliminate MC jitter on zero-effect decoys
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1337)
            for _ in range(horizon):
                nxt_mean, nxt_var = self.forward_step(cur)
                # Re-clamp intervened variables at every rollout step (sustained `do(X=x)` policy)
                for var, val in do_interventions.items():
                    idx = VARIABLES.index(var)
                    nxt_mean[:, idx] = float(val)
                    nxt_var[:, idx] = 1e-6
                traj_passes.append(nxt_mean.cpu().numpy())
                var_passes.append(nxt_var.cpu().numpy())
                cur = nxt_mean

        # Shape: (H, P, D)
        traj_arr = np.stack(traj_passes, axis=0)
        var_arr = np.stack(var_passes, axis=0)

        mean_traj = traj_arr.mean(axis=1)  # (H, D)
        epistemic_var = traj_arr.var(axis=1)
        aleatoric_var = var_arr.mean(axis=1)
        total_std = np.sqrt(temperature * np.maximum(aleatoric_var + epistemic_var, 1e-8))

        low_traj = mean_traj - 1.96 * total_std
        high_traj = mean_traj + 1.96 * total_std

        risk_idx = VARIABLES.index("failure_risk")
        risk_before = float(current_state["failure_risk"])
        risk_after = float(np.clip(mean_traj[-1, risk_idx], 0.0, 1.0))
        risk_std = float(total_std[-1, risk_idx])
        risk_low = float(np.clip(risk_after - 1.96 * risk_std, 0.0, 1.0))
        risk_high = float(np.clip(risk_after + 1.96 * risk_std, 0.0, 1.0))

        return {
            "trajectory": {v: mean_traj[:, i].tolist() for i, v in enumerate(VARIABLES)},
            "trajectory_low": {
                v: np.clip(low_traj[:, i], VARIABLE_META[v]["min"], VARIABLE_META[v]["max"]).tolist()
                for i, v in enumerate(VARIABLES)
            },
            "trajectory_high": {
                v: np.clip(high_traj[:, i], VARIABLE_META[v]["min"], VARIABLE_META[v]["max"]).tolist()
                for i, v in enumerate(VARIABLES)
            },
            "risk_before": risk_before,
            "risk_after": risk_after,
            "risk_after_std": risk_std,
            "risk_after_low": risk_low,
            "risk_after_high": risk_high,
            "risk_reduction": risk_before - risk_after,
        }


def train_causal_twin(
    df_train: pd.DataFrame,
    causal_engine: Optional[DynamicCausalEngine] = None,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 3e-3,
    use_causal_mask: bool = True,
    use_temporal_lags: bool = True,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[StructuralCausalTwin, DynamicCausalEngine]:
    """Discover causal graph and train the StructuralCausalTwin equations."""
    torch.manual_seed(seed)

    if causal_engine is None:
        causal_engine = DynamicCausalEngine()
        causal_engine.fit(df_train, seed=seed)

    mat = df_train[VARIABLES].to_numpy(dtype=np.float32)
    mean = mat.mean(axis=0)
    std = np.maximum(mat.std(axis=0), 1e-4)

    twin = StructuralCausalTwin(
        use_causal_mask=use_causal_mask,
        use_temporal_lags=use_temporal_lags,
    ).to(device)
    twin.set_norm_stats(mean, std)
    twin.set_causal_graph(causal_engine)

    X_prev = torch.from_numpy(mat[:-1]).to(device)
    Y_next = torch.from_numpy(mat[1:]).to(device)
    loader = DataLoader(TensorDataset(X_prev, Y_next), batch_size=batch_size, shuffle=True)

    opt = torch.optim.AdamW(twin.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    risk_idx = VARIABLES.index("failure_risk")

    for _ in range(epochs):
        twin.train()
        for xb, yb in loader:
            z_prev = twin._normalize_phys(xb)
            total_loss = torch.tensor(0.0, device=device)
            for t_idx, var in enumerate(VARIABLES):
                masked_in = z_prev * twin.parent_mask[t_idx : t_idx + 1, :]
                if not twin.use_temporal_lags:
                    masked_in = masked_in.clone()
                    masked_in[:, t_idx] = 0.0
                out = twin.node_nets[var](masked_in)
                mu_raw = out[:, 0]
                log_var = torch.clamp(out[:, 1], min=-6.0, max=3.0)

                if t_idx == risk_idx:
                    # Importance-weighted BCE so rare high-risk failure regimes match true sigmoid hazard
                    bce_raw = F.binary_cross_entropy_with_logits(mu_raw, yb[:, t_idx], reduction="none")
                    row_w = torch.where(yb[:, t_idx] > 0.15, 10.0, 1.0)
                    bce = (bce_raw * row_w).mean()
                    prob = torch.sigmoid(mu_raw)
                    var_p = torch.exp(log_var) * ((prob.detach() * (1.0 - prob.detach())) ** 2) + 1e-4
                    nll_r = 0.5 * (torch.log(var_p) + ((yb[:, t_idx] - prob) ** 2) / var_p)
                    total_loss = total_loss + 5.5 * bce + 0.20 * (nll_r * row_w).mean()
                else:
                    y_norm = (yb[:, t_idx] - twin.norm_mean[t_idx]) / twin.norm_std[t_idx]
                    nll = 0.5 * (math.log(2.0 * math.pi) + log_var + ((y_norm - mu_raw) ** 2) / torch.exp(log_var))
                    total_loss = total_loss + nll.mean()

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(twin.parameters(), 2.0)
            opt.step()
        scheduler.step()

    twin.eval()
    return twin, causal_engine


def fit_twin_temperature(
    twin: StructuralCausalTwin,
    df_val: pd.DataFrame,
    target_coverage: float = 0.95,
    n_passes: int = 16,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float]:
    """Calibrate variance temperature on held-out validation trajectories."""
    from .simulator import CausalPlantSim

    twin.enable_mc_dropout()
    z_sq_list: List[float] = []
    # Evaluate 40 multi-step rollouts across validation DataFrame
    for idx in range(50, min(len(df_val) - 20, 850), 20):
        init_state = {v: float(df_val.iloc[idx][v]) for v in VARIABLES}
        do_map = {"coolant_flow": float(np.clip(init_state["coolant_flow"] * 1.15, 4.0, 30.0))}
        sim_out = twin.simulate_do(init_state, do_map, horizon=10, n_passes=n_passes, temperature=1.0, device=device)
        _, true_risk = CausalPlantSim.simulate_do_oracle(init_state, do_map, horizon=10)
        std = max(sim_out["risk_after_std"], 1e-4)
        z_sq_list.append(((true_risk - sim_out["risk_after"]) ** 2) / (std ** 2))

    arr = np.asarray(z_sq_list, dtype=np.float64)
    pre_cov = float(np.mean(arr <= (1.96 ** 2)))
    temp = float(np.clip(np.quantile(arr, target_coverage) / (1.96 ** 2), 0.4, 6.0))
    post_cov = float(np.mean(arr <= temp * (1.96 ** 2)))
    return temp, pre_cov, post_cov


def save_twin_checkpoint(
    twin: StructuralCausalTwin,
    causal_engine: DynamicCausalEngine,
    path: str | Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": twin.state_dict(),
            "config": {
                "use_causal_mask": twin.use_causal_mask,
                "use_temporal_lags": twin.use_temporal_lags,
                "dropout_p": twin.dropout_p,
            },
            "adj_matrix": causal_engine.adj_matrix,
            "self_lags": causal_engine.self_lags,
            "edges": causal_engine.edges,
            "cor_vs_cause": causal_engine.cor_vs_cause,
            "extra": extra or {},
        },
        p,
    )


def load_twin_checkpoint(
    path: str | Path,
    device: torch.device = torch.device("cpu"),
) -> Tuple[StructuralCausalTwin, DynamicCausalEngine, Dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    twin = StructuralCausalTwin(**payload["config"]).to(device)
    twin.load_state_dict(payload["state_dict"])
    twin.eval()

    ce = DynamicCausalEngine()
    ce.adj_matrix = payload["adj_matrix"]
    ce.self_lags = payload.get("self_lags", ce.self_lags)
    ce.edges = payload["edges"]
    ce.cor_vs_cause = payload["cor_vs_cause"]
    ce._fitted = True
    return twin, ce, payload.get("extra", {})
