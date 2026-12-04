"""CausalTwin Dynamic Dark-Theme Dashboard (Streamlit + Plotly).

Tabs:
    1. Dynamic Causal Graph & Live Twin (Network DAG + Correlation vs Causation + Telemetry)
    2. Interactive "What-If" do(X) Counterfactual Simulator (with 95% CI bands)
    3. Judge "Break It" Root-Cause Challenge (Verified against true SCM oracle)
    4. 5-Seed Analytical Proof Matrix, Ablations, PICP & Abstention Curve (from JSON only)
    5. Public Tabular Maintenance Benchmark (honestly labeled i.i.d. AI4I-2020-style replay)
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List
import httpx
import plotly.graph_objects as go
import streamlit as st


API_URL = os.getenv("CAUSALTWIN_API_URL", "http://127.0.0.1:8000")

# Fixed layered coordinates for clean readable causal DAG layout
NODE_POSITIONS = {
    "coolant_flow": (0.0, 2.2),
    "conveyor_speed": (0.0, 1.0),
    "lubrication_rate": (0.0, -0.2),
    "ambient_load": (0.0, -1.4),
    "motor_current": (1.6, 1.0),
    "bearing_vibration": (1.6, -0.2),
    "core_temp": (3.1, 0.9),
    "cabinet_fan_rpm": (4.5, -1.1),  # Downstream symptom sink!
    "failure_risk": (4.7, 0.9),
}

ROLE_COLORS = {
    "ROOT_CAUSE": "#10b981",
    "MEDIATOR": "#38bdf8",
    "DOWNSTREAM_SYMPTOM": "#f59e0b",
    "NEGLIGIBLE": "#64748b",
    "OUTCOME": "#ef4444",
}

st.set_page_config(
    page_title="CausalTwin — AI That Discovers Why a System Is Failing",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #060b16; color: #e2e8f0; }
    .ct-banner {
        background: linear-gradient(120deg, #0f172a 0%, #111c33 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 14px;
    }
    .ct-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .ct-rec {
        background: #052e16;
        border: 1px solid #10b981;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .ct-decoy {
        background: #451a03;
        border: 1px solid #f59e0b;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }
    .pill-nom { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }
    .pill-elev { background: #78350f; color: #fcd34d; border: 1px solid #f59e0b; }
    .pill-crit { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
    .pill-unc { background: #334155; color: #e2e8f0; border: 1px solid #94a3b8; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> Dict[str, Any]:
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{API_URL}{path}")
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    with httpx.Client(timeout=12.0) as client:
        r = client.post(f"{API_URL}{path}", json=payload)
        r.raise_for_status()
        return r.json()


def build_causal_graph_figure(
    edges: List[Dict[str, Any]],
    cor_vs_cause: List[Dict[str, Any]],
    values: Dict[str, float],
    true_root_cause: str | None = None,
) -> go.Figure:
    role_map = {c["variable"]: c["classification"] for c in cor_vs_cause}
    role_map["failure_risk"] = "OUTCOME"
    corr_map = {c["variable"]: c["obs_correlation"] for c in cor_vs_cause}
    ce_map = {c["variable"]: c["causal_effect_on_risk"] for c in cor_vs_cause}

    fig = go.Figure()

    # Draw directed causal edges with arrowheads
    for e in edges:
        src, dst = e["source"], e["target"]
        if src not in NODE_POSITIONS or dst not in NODE_POSITIONS:
            continue
        x0, y0 = NODE_POSITIONS[src]
        x1, y1 = NODE_POSITIONS[dst]
        w = float(e["weight"])
        conf = float(e["confidence"])
        edge_col = "#38bdf8" if w > 0 else "#34d399"
        if dst == "cabinet_fan_rpm":
            edge_col = "#f59e0b"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=max(1.5, min(6.0, abs(w) * 7.0)), color=edge_col),
                opacity=max(0.35, conf),
                hoverinfo="text",
                text=f"{src} → {dst} (weight={w:+.2f}, conf={conf:.0%})",
                showlegend=False,
            )
        )
        # Arrow annotation pointing slightly short of node center
        ax = x0 + 0.80 * (x1 - x0)
        ay = y0 + 0.80 * (y1 - y0)
        fig.add_annotation(
            x=ax,
            y=ay,
            ax=x0 + 0.65 * (x1 - x0),
            ay=y0 + 0.65 * (y1 - y0),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=1.8,
            arrowcolor=edge_col,
        )

    # Dashed red visual cue showing spurious correlation trap (cabinet_fan_rpm <-/-> failure_risk)
    fx, fy = NODE_POSITIONS["cabinet_fan_rpm"]
    rx, ry = NODE_POSITIONS["failure_risk"]
    fig.add_trace(
        go.Scatter(
            x=[fx, rx],
            y=[fy, ry],
            mode="lines",
            line=dict(width=2.0, color="#ef4444", dash="dot"),
            hoverinfo="text",
            text="Spurious correlation only (r high, do() effect ≈ 0)",
            name="Spurious Correlation (No Causal Link)",
        )
    )

    # Draw nodes
    xs, ys, colors, sizes, labels, hovers = [], [], [], [], [], []
    for var, (nx, ny) in NODE_POSITIONS.items():
        role = role_map.get(var, "MEDIATOR")
        col = ROLE_COLORS.get(role, "#38bdf8")
        sz = 34 if var == "failure_risk" else (30 if var == true_root_cause else 24)
        val = values.get(var, 0.0)
        val_txt = f"{val:.1%}" if var == "failure_risk" else f"{val:.1f}"
        xs.append(nx)
        ys.append(ny)
        colors.append(col)
        sizes.append(sz)
        tag = " [SYMPTOM]" if role == "DOWNSTREAM_SYMPTOM" else (" ★ROOT" if var == true_root_cause else "")
        labels.append(f"<b>{var}</b>{tag}<br>{val_txt}")
        hovers.append(
            f"{var}<br>Role: {role}<br>Value: {val_txt}<br>"
            f"Obs Corr: {corr_map.get(var, 0.0):+.2f} | Causal Effect: {ce_map.get(var, 0.0):+.2f}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(width=2, color="#f8fafc")),
            text=labels,
            textposition="top center",
            textfont=dict(size=11, color="#e2e8f0"),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text="Live Discovered Structural Causal Graph (Lag-1 SCM + Bootstrap)", font=dict(size=14, color="#f8fafc"), x=0.01, y=0.96),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1120",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.7, 5.4]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-2.0, 2.9]),
        height=415,
        margin=dict(l=15, r=15, t=48, b=42),
        legend=dict(orientation="h", yanchor="top", y=-0.03, xanchor="center", x=0.5, font=dict(color="#fca5a5", size=11)),
    )
    return fig


def build_telemetry_chart(history: List[Dict[str, Any]]) -> go.Figure:
    steps = [h["step"] for h in history]
    fig = go.Figure()
    series = [
        ("core_temp", "Core Temp (°C)", "#f97316"),
        ("coolant_flow", "Coolant Flow (L/min)", "#10b981"),
        ("bearing_vibration", "Vibration (mm/s)", "#38bdf8"),
        ("failure_prob", "Failure Prob (%)", "#ef4444"),
    ]
    for key, label, col in series:
        if key == "failure_prob":
            y = [h["failure_prob"] * 100.0 for h in history]
        else:
            y = [h["values"][key] for h in history]
        fig.add_trace(go.Scatter(x=steps, y=y, mode="lines", name=label, line=dict(color=col, width=2.3)))

    fig.update_layout(
        title=dict(text="Live Heterogeneous Telemetry Stream", font=dict(size=14, color="#f8fafc"), x=0.01, y=0.95),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1120",
        font=dict(color="#cbd5e1", size=11),
        height=320,
        margin=dict(l=40, r=15, t=44, b=62),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=10)),
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
    )
    return fig


# --- Sidebar Controls ---
with st.sidebar:
    st.title("🧠 CausalTwin Engine")
    st.caption("Interventional Causality > Correlation")

    if st.button("🔄 Reset Demo", type="primary", use_container_width=True):
        api_post("/reset")
        st.rerun()

    live_stream = st.toggle("Live Stream", value=False)
    show_gt = st.toggle("Judge Mode (Show True Root Cause)", value=True)

    c1, c2 = st.columns(2)
    if c1.button("Step +1", use_container_width=True):
        api_post("/tick?steps=1")
    if c2.button("Step +8", use_container_width=True):
        api_post("/tick?steps=8")

    st.divider()
    st.subheader("Inject Failure Scenarios")
    if st.button("💧 Coolant Starvation (45 steps)", use_container_width=True):
        api_post("/fail", {"scenario": "coolant_starvation", "duration": 60})
        api_post("/tick?steps=24")
    if st.button("⚙️ Bearing Dry Run (45 steps)", use_container_width=True):
        api_post("/fail", {"scenario": "bearing_dry_run", "duration": 60})
        api_post("/tick?steps=24")
    if st.button("⚡ Overload Surge (45 steps)", use_container_width=True):
        api_post("/fail", {"scenario": "overload_surge", "duration": 60})
        api_post("/tick?steps=24")
    if st.button("🎭 Spurious Fan Trap (Decoy!)", use_container_width=True):
        api_post("/fail", {"scenario": "spurious_fan_trap", "duration": 60})
        api_post("/tick?steps=24")

    st.divider()
    if st.button("🔁 Re-Discover Graph from Live Buffer", use_container_width=True):
        api_post("/rediscover")

# --- Fetch Current State ---
try:
    if live_stream:
        resp = api_post("/tick?steps=2")
    else:
        resp = api_get("/history?limit=120")
except Exception as exc:
    st.error(f"Cannot connect to CausalTwin backend at `{API_URL}`: {exc}")
    st.info("Launch with `./run.sh` or `uvicorn backend.main:app --port 8000`.")
    st.stop()

latest: Dict[str, Any] = resp["latest"]
history: List[Dict[str, Any]] = resp.get("history", [])
events: List[Dict[str, Any]] = resp.get("events", [])
scoreboard: Dict[str, Any] = resp.get("scoreboard", {})

# --- Top Diagnosis & Minimal Intervention Banner ---
status_lbl = latest.get("status_label", "NOMINAL")
pill_cls = {
    "NOMINAL": "pill-nom",
    "ELEVATED_RISK": "pill-elev",
    "CRITICAL": "pill-crit",
    "UNCERTAIN": "pill-unc",
}.get(status_lbl, "pill-nom")

fail_p = float(latest.get("failure_prob", 0.0))
fail_std = float(latest.get("failure_prob_std", 0.0))
rec = latest.get("recommendation")
decoy = latest.get("decoy_comparison")
gt_txt = f"&nbsp;|&nbsp; True Root Cause: <code>{latest.get('true_root_cause')}</code>" if (show_gt and latest.get("true_root_cause")) else ""

st.markdown(
    f"""
    <div class="ct-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <span class="pill {pill_cls}">{status_lbl}</span>
                &nbsp;&nbsp;
                <strong style="font-size:17px;">Failure Probability: {fail_p:.1%}</strong>
                <span style="color:#94a3b8;">(± {fail_std:.1%})</span>
                &nbsp;|&nbsp; Step <code>{latest.get('step')}</code>
                {gt_txt}
            </div>
            <div style="font-size:13px; color:#cbd5e1;">
                <strong>CausalTwin Diagnosis:</strong> {latest.get('explanation', '')}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if rec:
    rc1, rc2, rc3 = st.columns([2.2, 2.2, 1.0])
    with rc1:
        st.markdown(
            f'<div class="ct-rec"><strong>✅ Smallest Preventive Intervention:</strong><br/>{rec["explanation"]}</div>',
            unsafe_allow_html=True,
        )
    with rc2:
        if decoy:
            st.markdown(
                f'<div class="ct-decoy"><strong>⚠️ Spurious Correlation Rejected:</strong><br/>{decoy["explanation"]}</div>',
                unsafe_allow_html=True,
            )
    with rc3:
        if st.button("⚡ Apply Recommended do()", type="primary", use_container_width=True):
            api_post("/intervene", {"interventions": rec["interventions"], "horizon": 15})
            api_post("/tick?steps=12")
            st.rerun()

# --- 5 Tabs ---
tab_graph, tab_whatif, tab_challenge, tab_bench, tab_public = st.tabs(
    [
        "🕸️ Dynamic Causal Graph & Twin",
        "🔮 What-If do(X) Simulator",
        "🎯 Judge 'Break It' Challenge",
        "📊 5-Seed Proof Matrix & Ablations",
        "🏭 Public Benchmark Replay",
    ]
)

with tab_graph:
    g_col, t_col = st.columns([1.35, 1.0])
    with g_col:
        gt_root = latest.get("true_root_cause") if show_gt else None
        gfig = build_causal_graph_figure(
            edges=latest.get("edges", []),
            cor_vs_cause=latest.get("cor_vs_cause", []),
            values=latest.get("values", {}),
            true_root_cause=gt_root,
        )
        st.plotly_chart(gfig, use_container_width=True)

    with t_col:
        st.plotly_chart(build_telemetry_chart(history), use_container_width=True)
        st.markdown("**Heterogeneous System Event Feed**")
        if events:
            st.dataframe(list(reversed(events[-6:])), use_container_width=True, hide_index=True)
        else:
            st.caption("No warning events in current window.")

    st.subheader("Correlation vs. Interventional Causality Audit")
    cor_rows = latest.get("cor_vs_cause", [])
    if cor_rows:
        st.dataframe(
            [
                {
                    "Variable": r["variable"],
                    "Obs Correlation (r)": f"{r['obs_correlation']:+.2f}",
                    "Causal Path Effect on Failure": f"{r['causal_effect_on_risk']:+.2f}",
                    "Causal Classification": r["classification"],
                    "Explanation": r["explanation"],
                }
                for r in cor_rows
            ],
            use_container_width=True,
            hide_index=True,
        )

    lat = latest.get("latency_ms", {})
    if lat:
        st.caption(
            f"Latency Budget: Simulator {lat.get('simulator_ms', 0):.2f} ms | "
            f"MC Uncertainty {lat.get('mc_uncertainty_ms', 0):.2f} ms | "
            f"Intervention Search {lat.get('intervention_search_ms', 0):.2f} ms | "
            f"Total: **{lat.get('total_ms', 0):.2f} ms**"
        )

with tab_whatif:
    st.subheader("Interactive Pearl do(X = x) Counterfactual Simulator")
    st.caption("Select any variable—including the spurious decoy `cabinet_fan_rpm`—to simulate a 15-step graph-mutilated intervention.")
    wc1, wc2, wc3 = st.columns([1.2, 1.2, 1.0])
    with wc1:
        wi_var = st.selectbox(
            "Intervene on Variable do(X)",
            ["coolant_flow", "conveyor_speed", "lubrication_rate", "cabinet_fan_rpm"],
        )
    with wc2:
        wi_pct = st.slider("Relative Change (%)", min_value=-50, max_value=220, value=120 if wi_var in ("coolant_flow", "lubrication_rate") else -25, step=5)
    with wc3:
        horizon = st.slider("Rollout Horizon (steps)", min_value=5, max_value=30, value=15, step=5)

    sim_res = api_post("/whatif", {"interventions": {wi_var: wi_pct / 100.0}, "horizon": horizon})
    cand = sim_res["intervention"]
    base = sim_res["baseline_no_action"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Failure Risk", f"{cand['risk_before']:.1%}")
    m2.metric("Predicted Risk After do()", f"{cand['risk_after']:.1%}", delta=f"{-cand['risk_reduction']*100:+.1f} pts", delta_color="inverse")
    m3.metric("95% Confidence Interval", f"{cand['risk_after_low']:.1%} – {cand['risk_after_high']:.1%}")
    m4.metric("Intervention Cost", f"{cand['cost']:.1f}")

    st.info(cand["explanation"])

    # Trajectory plot comparing Baseline vs do(X)
    steps_h = list(range(1, horizon + 1))
    fig_cf = go.Figure()
    base_risk = [v * 100.0 for v in base["trajectory"]["failure_risk"]]
    do_risk = [v * 100.0 for v in cand["trajectory"]["failure_risk"]]
    do_lo = [v * 100.0 for v in cand["trajectory_low"]["failure_risk"]]
    do_hi = [v * 100.0 for v in cand["trajectory_high"]["failure_risk"]]

    fig_cf.add_trace(
        go.Scatter(
            x=steps_h + steps_h[::-1],
            y=do_hi + do_lo[::-1],
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.22)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% CI after do(X)",
        )
    )
    fig_cf.add_trace(go.Scatter(x=steps_h, y=base_risk, mode="lines", name="No Intervention (Baseline)", line=dict(color="#ef4444", dash="dash", width=2.5)))
    fig_cf.add_trace(go.Scatter(x=steps_h, y=do_risk, mode="lines", name=f"do({wi_var} {wi_pct:+d}%)", line=dict(color="#10b981", width=3.0)))
    fig_cf.update_layout(
        title=dict(text="Counterfactual Failure Probability Rollout", x=0.01, y=0.95),
        xaxis=dict(title="Future Steps", gridcolor="#1e293b"),
        yaxis=dict(title="Failure Probability (%)", range=[0, 102], gridcolor="#1e293b"),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        height=370,
        margin=dict(l=45, r=15, t=48, b=62),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_cf, use_container_width=True)

with tab_challenge:
    st.subheader("🎯 Judge 'Break It' Root-Cause Challenge")
    st.caption("Inject a failure, test either CausalTwin's recommended intervention or the decoy fan knob, and score against the true ground-truth SCM oracle!")

    jc1, jc2 = st.columns(2)
    with jc1:
        if st.button("1. Inject Random/Selected Fault & Advance 15 Ticks", use_container_width=True):
            api_post("/fail", {"scenario": "spurious_fan_trap", "duration": 50})
            api_post("/tick?steps=15")
            st.rerun()
        if rec and st.button("2A. Test CausalTwin's Recommended Intervention vs Oracle", type="primary", use_container_width=True):
            res = api_post("/challenge/verify", {"interventions": rec["interventions"], "horizon": 15})
            st.session_state["last_challenge"] = res["result"]
            st.rerun()
        if st.button("2B. Test Correlational Decoy (cabinet_fan_rpm -30%) vs Oracle", use_container_width=True):
            res = api_post("/challenge/verify", {"interventions": {"cabinet_fan_rpm": -0.30}, "horizon": 15})
            st.session_state["last_challenge"] = res["result"]
            st.rerun()

    with jc2:
        att = scoreboard.get("attempted", 0)
        prv = scoreboard.get("prevented", 0)
        mae = (scoreboard.get("mae_sum", 0.0) / att) if att else 0.0
        s1, s2, s3 = st.columns(3)
        s1.metric("Challenges Run", att)
        s2.metric("Failures Prevented", f"{prv}/{att}" if att else "0/0")
        s3.metric("Mean |Pred - Oracle| Error", f"{mae:.1%}")

        if "last_challenge" in st.session_state:
            lc = st.session_state["last_challenge"]
            st.json(lc)

    if scoreboard.get("history"):
        st.dataframe(list(reversed(scoreboard["history"])), use_container_width=True, hide_index=True)

with tab_bench:
    bench = api_get("/benchmarks")
    if not bench:
        st.info("Run `python -m backend.benchmark_suite` to generate 5-seed benchmarks.")
    else:
        st.caption(
            f"All numbers below are loaded directly from `data/benchmark_results.json` "
            f"(disjoint seeds: train={bench['protocol']['train_seeds']}, val=[{bench['protocol']['val_seed']}], test={bench['protocol']['test_seeds']})."
        )
        s = bench["summary"]
        cal = bench["calibration"]
        lat = bench["latency_budget"]

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Causal Graph F1 (5 seeds)", f"{s['discovery_f1']['mean']:.3f} ± {s['discovery_f1']['std']:.3f}")
        b2.metric("Spurious Decoy Rejected", f"{s['decoy_rejected']['mean']*100:.0f}% ± {s['decoy_rejected']['std']*100:.0f}%")
        b3.metric("95% Interval PICP (5 seeds)", f"{cal['test_5seed_picp']['mean']*100:.1f}% ± {cal['test_5seed_picp']['std']*100:.1f}%")
        b4.metric("20x MC do() Rollout", f"{lat['mc_do_rollout_20x_ms']:.2f} ms")

        bc1, bc2 = st.columns(2)
        with bc1:
            st.markdown("**Counterfactual `do(X)` Error & Prevention vs. Correlational Baselines**")
            methods = ["Obs Mean", "RF (Correlational)", "CausalTwin (Ours)"]
            maes = [s["mae_do_obs_mean"]["mean"], s["mae_do_rf_corr"]["mean"], s["mae_do_full"]["mean"]]
            mae_stds = [s["mae_do_obs_mean"]["std"], s["mae_do_rf_corr"]["std"], s["mae_do_full"]["std"]]
            fig_m = go.Figure(
                go.Bar(
                    x=methods,
                    y=maes,
                    error_y=dict(type="data", array=mae_stds, visible=True),
                    marker_color=["#64748b", "#f59e0b", "#10b981"],
                    text=[f"{m:.3f}" for m in maes],
                    textposition="outside",
                )
            )
            fig_m.update_layout(
                yaxis=dict(title="do(X) Failure Risk MAE (Lower is Better)", gridcolor="#1e293b"),
                paper_bgcolor="#0f172a",
                plot_bgcolor="#0b1120",
                font=dict(color="#e2e8f0"),
                height=310,
                margin=dict(t=20, b=30),
            )
            st.plotly_chart(fig_m, use_container_width=True)

        with bc2:
            st.markdown("**Selective Accuracy (Abstention Curve)**")
            ab_curve = bench.get("abstention_curve", [])
            if ab_curve:
                fig_ab = go.Figure(
                    go.Scatter(
                        x=[p["coverage"] * 100 for p in ab_curve],
                        y=[p["selective_accuracy"] * 100 for p in ab_curve],
                        mode="lines+markers",
                        line=dict(color="#38bdf8", width=3),
                    )
                )
                fig_ab.update_layout(
                    xaxis=dict(title="Coverage (%)", gridcolor="#1e293b"),
                    yaxis=dict(title="Selective Accuracy (Within ±12% Error)", range=[50, 102], gridcolor="#1e293b"),
                    paper_bgcolor="#0f172a",
                    plot_bgcolor="#0b1120",
                    font=dict(color="#e2e8f0"),
                    height=310,
                    margin=dict(t=20, b=30),
                )
                st.plotly_chart(fig_ab, use_container_width=True)

        st.markdown("**Controlled Ablation Study (5 Test Seeds Mean ± Std)**")
        st.dataframe(
            [
                {
                    "Variant": ab["variant"],
                    "do() MAE": f"{ab['do_mae']['mean']:.3f} ± {ab['do_mae']['std']:.3f}",
                    "Decoy Error": f"{ab['decoy_err']['mean']:.3f} ± {ab['decoy_err']['std']:.3f}" if ab["decoy_err"]["mean"] > 0 or "Mask" in ab["variant"] or "Full" in ab["variant"] else "—",
                    "Prevention Rate": f"{ab['prevention_rate']['mean']*100:.1f}% ± {ab['prevention_rate']['std']*100:.1f}%",
                    "Verdict": ab["verdict"],
                }
                for ab in bench.get("ablations", [])
            ],
            use_container_width=True,
            hide_index=True,
        )

with tab_public:
    st.subheader("Public Predictive-Maintenance Tabular Benchmark (AI4I-2020 Schema)")
    st.warning(
        "Honest scope note: Rows in this benchmark (`data/ai4i_public_benchmark.csv`, 1,500 rows) follow the public synthetic tabular AI4I-2020 schema and are i.i.d. (non-temporal). "
        "Therefore this tab demonstrates static cross-feature reconstruction & speed-vs-torque counterfactuals rather than temporal GRU dynamics."
    )
    pc1, pc2, pc3 = st.columns(3)
    row_idx = pc1.number_input("Sample Row Index", min_value=0, max_value=1499, value=12, step=1)
    mask_torque = pc2.toggle("Mask Torque Sensor (Cross-Feature Reconstruction)", value=True)
    speed_delta = pc3.slider("Static Counterfactual: Rotational Speed Δ (%)", min_value=-30, max_value=30, value=15, step=5)

    pub = api_post(
        "/public-benchmark",
        {"row_idx": int(row_idx), "rot_speed_delta_pct": speed_delta / 100.0, "mask_torque": mask_torque},
    )
    pm1, pm2, pm3, pm4 = st.columns(4)
    pm1.metric("True Torque (Nm)", f"{pub['true_torque_nm']:.2f}")
    pm2.metric(
        "Reconstructed Torque (95% CI)" if mask_torque else "Observed Torque",
        f"{pub['reconstructed_torque_nm']:.2f}" if mask_torque else f"{pub['true_torque_nm']:.2f}",
        delta=f"[{pub['torque_ci_low']:.1f}, {pub['torque_ci_high']:.1f}]",
    )
    pm3.metric("Original Failure Prob", f"{pub['orig_fail_prob']:.1%}")
    pm4.metric("After Speed Intervention", f"{pub['cf_fail_prob']:.1%}", delta=f"{(pub['cf_fail_prob'] - pub['orig_fail_prob'])*100:+.1f} pts", delta_color="inverse")

    st.dataframe(pub.get("sample_table", []), use_container_width=True, hide_index=True)

if live_stream:
    time.sleep(0.45)
    st.rerun()
