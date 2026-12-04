"""Dynamic Causal Discovery Engine: Lagged Sparse SCM + Bootstrap + Do-Calculus Separation.

Continuously estimates directed causal relationships from heterogeneous time-series,
computes bootstrap confidence intervals per edge, and explicitly separates
observational correlation from true interventional causal impact on failure_risk.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .schema import (
    ACTIONABLE_KNOBS,
    FEATURE_VARIABLES,
    TRUE_CAUSAL_EDGES,
    VARIABLES,
    CausalEdge,
    CorrelationVsCausation,
    EdgeType,
)


class DynamicCausalEngine:
    """Discovers directed lag-1 causal graph and separates correlation from causation."""

    def __init__(self, edge_threshold: float = 0.058, n_bootstrap: int = 6) -> None:
        self.edge_threshold = float(edge_threshold)
        self.n_bootstrap = int(n_bootstrap)
        self.var_names = list(VARIABLES)
        self.n_vars = len(self.var_names)
        self.adj_matrix = np.zeros((self.n_vars, self.n_vars), dtype=np.float32)  # cross edges [source, target]
        self.self_lags = np.zeros(self.n_vars, dtype=np.float32)
        self.edges: List[CausalEdge] = []
        self.cor_vs_cause: List[CorrelationVsCausation] = []
        self._fitted = False

    @staticmethod
    def _fit_lagged_weights(
        X_prev: np.ndarray,
        X_next: np.ndarray,
        risk_row_weights: np.ndarray | None = None,
        l1_penalty: float = 0.024,
        epochs: int = 240,
        lr: float = 0.04,
    ) -> np.ndarray:
        """Fit sparse standardized lag-1 structural matrix W[source, target]."""
        d = X_prev.shape[1]
        X_t = torch.from_numpy(X_prev.astype(np.float32))
        Y_t = torch.from_numpy(X_next.astype(np.float32))

        W_init = torch.eye(d, dtype=torch.float32) * 0.65
        risk_idx = VARIABLES.index("failure_risk")
        W_init[risk_idx, risk_idx] = 0.0
        W = nn.Parameter(W_init)
        opt = torch.optim.Adam([W], lr=lr)

        # Structural prior: failure_risk is a pure outcome sink (no outgoing edges, no self-lag confounding)
        sink_mask = torch.ones((d, d), dtype=torch.float32)
        sink_mask[risk_idx, :] = 0.0
        sink_mask[risk_idx, risk_idx] = 0.0

        col_weights = torch.ones((len(X_prev), d), dtype=torch.float32)
        if risk_row_weights is not None:
            rw = torch.from_numpy(risk_row_weights.astype(np.float32))
            col_weights[:, risk_idx] = rw / torch.clamp(rw.mean(), min=1e-4)

        for _ in range(epochs):
            W_eff = W * sink_mask
            pred = X_t @ W_eff
            sq_err = ((Y_t - pred) ** 2) * col_weights
            mse = torch.mean(sq_err)
            # Slightly stronger L1 on outcome column to reject correlated upstream proxies
            off_diag = torch.abs(W_eff * (1.0 - torch.eye(d)))
            col_l1 = torch.ones(d, dtype=torch.float32) * l1_penalty
            col_l1[risk_idx] = l1_penalty * 5.0
            loss = mse + torch.sum(off_diag * col_l1.unsqueeze(0)) / d
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            W_final = (W * sink_mask).numpy()
        return W_final

    def fit(self, df: pd.DataFrame, seed: int = 42) -> List[CausalEdge]:
        """Discover directed causal graph + bootstrap uncertainty intervals from telemetry."""
        rng = np.random.default_rng(seed)
        mat = df[self.var_names].to_numpy(dtype=np.float32).copy()
        risk_idx = self.var_names.index("failure_risk")
        raw_risk = mat[:, risk_idx].copy()
        # Transform bounded probability outcome to log-odds so sigmoid hazards remain linear in structural discovery
        p_clip = np.clip(raw_risk, 1e-3, 1.0 - 1e-3)
        mat[:, risk_idx] = np.log(p_clip / (1.0 - p_clip))

        # Fit outcome hazard parents strictly on active (non-saturated) hazard rows so flat baseline doesn't induce proxy weights
        active_mask = (raw_risk[1:] > 0.075).astype(np.float32)
        risk_weights = active_mask if active_mask.sum() >= 25 else np.ones_like(active_mask)

        means = mat.mean(axis=0)
        stds = np.maximum(mat.std(axis=0), 1e-4)
        normed = (mat - means) / stds

        X_prev = normed[:-1]
        X_next = normed[1:]
        n = len(X_prev)

        boot_weights: List[np.ndarray] = [self._fit_lagged_weights(X_prev, X_next, risk_row_weights=risk_weights)]
        for _ in range(self.n_bootstrap):
            idx = rng.choice(n, size=max(100, int(0.8 * n)), replace=True)
            boot_weights.append(
                self._fit_lagged_weights(X_prev[idx], X_next[idx], risk_row_weights=risk_weights[idx], epochs=180)
            )

        W_stack = np.stack(boot_weights, axis=0)  # (B, D, D)
        W_mean = W_stack.mean(axis=0)
        W_low = np.quantile(W_stack, 0.05, axis=0)
        W_high = np.quantile(W_stack, 0.95, axis=0)

        self.self_lags = np.clip(np.diag(W_mean), 0.0, 0.95).astype(np.float32)
        W_cross = W_mean.copy()
        np.fill_diagonal(W_cross, 0.0)
        self.adj_matrix = W_cross

        edges: List[CausalEdge] = []
        for s_idx, src in enumerate(self.var_names):
            for t_idx, dst in enumerate(self.var_names):
                if s_idx == t_idx:
                    continue
                w = float(W_mean[s_idx, t_idx])
                agree = float(np.mean(np.abs(W_stack[:, s_idx, t_idx]) > (self.edge_threshold * 0.55)))
                if abs(w) >= self.edge_threshold and agree >= 0.65:
                    edges.append(
                        CausalEdge(
                            source=src,
                            target=dst,
                            lag=1,
                            weight=w,
                            confidence=agree,
                            ci_low=float(W_low[s_idx, t_idx]),
                            ci_high=float(W_high[s_idx, t_idx]),
                            edge_type=EdgeType.CAUSAL,
                        )
                    )

        self.edges = sorted(edges, key=lambda e: abs(e.weight), reverse=True)
        self.cor_vs_cause = self.separate_correlation_vs_causation(df)
        self._fitted = True
        return self.edges

    def total_causal_effect_on_risk(self, horizon: int = 15) -> Dict[str, float]:
        """Compute total H-step interventional effect of a unit `do(X_i + 1σ)` shock on failure_risk.

        Uses graph mutilation: when intervening on node i, incoming edges into i are cut
        and i is held clamped at +1.0 for H steps, propagating strictly through discovered edges!
        """
        risk_idx = self.var_names.index("failure_risk")
        W = np.zeros((self.n_vars, self.n_vars), dtype=np.float32)
        for e in self.edges:
            if e.edge_type == EdgeType.CAUSAL:
                W[self.var_names.index(e.source), self.var_names.index(e.target)] = e.weight
        np.fill_diagonal(W, self.self_lags)

        effects: Dict[str, float] = {}
        for i, var in enumerate(FEATURE_VARIABLES):
            # Graph mutilation: clamp node i (remove incoming edges into i)
            W_do = W.copy()
            W_do[:, i] = 0.0
            state = np.zeros(self.n_vars, dtype=np.float32)
            state[i] = 1.0
            for _ in range(horizon):
                state = state @ W_do
                state[i] = 1.0
            effects[var] = float(state[risk_idx])
        return effects

    def separate_correlation_vs_causation(self, df: pd.DataFrame) -> List[CorrelationVsCausation]:
        """Compare observational Pearson correlation vs graph-mutilated interventional causal effect."""
        risk_series = df["failure_risk"].to_numpy(dtype=np.float64)
        do_effects = self.total_causal_effect_on_risk(horizon=15)
        results: List[CorrelationVsCausation] = []

        for var in FEATURE_VARIABLES:
            v_series = df[var].to_numpy(dtype=np.float64)
            if v_series.std() < 1e-8 or risk_series.std() < 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(v_series, risk_series)[0, 1])

            ce = float(do_effects[var])
            abs_ce = abs(ce)
            abs_corr = abs(corr)

            if abs_ce >= 0.06:
                cls = "ROOT_CAUSE" if var in ACTIONABLE_KNOBS or var == "ambient_load" else "MEDIATOR"
                direction = "increases" if ce > 0 else "reduces"
                expl = (
                    f"True causal driver: do({var} +1σ) {direction} failure_risk by {ce:+.2f}σ "
                    f"(obs r={corr:+.2f})."
                )
            elif abs_corr >= 0.25:
                cls = "DOWNSTREAM_SYMPTOM"
                expl = (
                    f"CORRELATION TRAP: high obs correlation (r={corr:+.2f}) with failure, "
                    f"but ~0 interventional effect ({ce:+.2f}σ). Changing {var} does NOT prevent failure."
                )
            else:
                cls = "NEGLIGIBLE"
                expl = f"Weak correlation (r={corr:+.2f}) and negligible causal effect ({ce:+.2f}σ)."

            results.append(
                CorrelationVsCausation(
                    variable=var,
                    obs_correlation=corr,
                    causal_effect_on_risk=ce,
                    classification=cls,
                    explanation=expl,
                )
            )

        return sorted(results, key=lambda c: abs(c.causal_effect_on_risk), reverse=True)

    def evaluate_graph_recovery(self) -> Dict[str, float]:
        """Evaluate discovered edges against TRUE_CAUSAL_EDGES (precision, recall, F1, SHD)."""
        true_set = {(s, t) for s, t, _ in TRUE_CAUSAL_EDGES}
        pred_set = {(e.source, e.target) for e in self.edges if e.edge_type == EdgeType.CAUSAL}
        tp = len(true_set & pred_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-8, prec + rec)
        shd = fp + fn
        return {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "shd": float(shd),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
        }
