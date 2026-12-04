"""SenseFusion Interactive Dashboard (Dark Telemetry Theme).

Visualizes:
    - Solid OBSERVED traces vs dashed INFERRED traces with 95% confidence bands
      and hatched INFERRED background regions
    - 4 Modality Status Cards with reliability gauges & plain-English diagnostics
    - Hidden-state probability bars, entropy gauge, UNCERTAIN refusal, & AI narrative
    - Provenance & Action-Gating Banner (emergency_stop LOCKED unless observed)
    - One-click 3-minute demo scenarios + custom failure injection & restore
    - Recalibration Self-Audit Card & Event Timeline
    - Analytical Evaluation, Baselines, Ablations, Calibration & Latency Budget tab
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List
import httpx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


API_URL = os.getenv("SENSEFUSION_API_URL", "http://127.0.0.1:8000")

PRIMARY_FEATURES = {
    "camera": ("motion_energy", "Motion Energy"),
    "audio": ("rms", "Audio RMS"),
    "vibration": ("accel_rms", "Vibration Accel RMS"),
    "temperature": ("temp_c", "Temperature (°C)"),
}

MODALITY_COLORS = {
    "camera": "#38bdf8",
    "audio": "#a78bfa",
    "vibration": "#f59e0b",
    "temperature": "#fb7185",
}


st.set_page_config(
    page_title="SenseFusion — Missing-Sensor Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120; color: #e2e8f0; }
    .sf-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .sf-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .badge-ok { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }
    .badge-deg { background: #78350f; color: #fcd34d; border: 1px solid #f59e0b; }
    .badge-miss { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
    .badge-prob { background: #1e3a8a; color: #93c5fd; border: 1px solid #3b82f6; margin-left: 6px; }
    .sf-banner {
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 14px;
        border: 1px solid #334155;
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
    }
    .sf-thought {
        background: #0f172a;
        border-left: 4px solid #38bdf8;
        padding: 12px 16px;
        border-radius: 0 10px 10px 0;
        font-size: 14px;
        color: #cbd5e1;
        margin-top: 8px;
    }
    .sf-audit {
        background: #052e16;
        border: 1px solid #16a34a;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> Dict[str, Any]:
    with httpx.Client(timeout=8.0) as client:
        r = client.get(f"{API_URL}{path}")
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    with httpx.Client(timeout=10.0) as client:
        r = client.post(f"{API_URL}{path}", json=payload)
        r.raise_for_status()
        return r.json()


def build_modality_chart(history: List[Dict[str, Any]], mod: str, feat_key: str, feat_label: str) -> go.Figure:
    steps = [h["step"] for h in history]
    vals = [h["reconstructed"][mod]["values"][feat_key] for h in history]
    lows = [h["reconstructed"][mod]["lower"][feat_key] for h in history]
    highs = [h["reconstructed"][mod]["upper"][feat_key] for h in history]
    provs = [h["reconstructed"][mod]["provenance"] for h in history]
    obs_raw = [h["reconstructed"][mod]["observed_values"][feat_key] for h in history]

    color = MODALITY_COLORS[mod]
    fig = go.Figure()

    # Contiguous INFERRED intervals -> hatched background + dashed line + 95% confidence band
    in_seg = False
    seg_start = 0
    for i, p in enumerate(provs + ["END"]):
        if p == "INFERRED" and not in_seg:
            in_seg = True
            seg_start = i
        elif p != "INFERRED" and in_seg:
            in_seg = False
            x0 = steps[seg_start]
            x1 = steps[i - 1]
            fig.add_vrect(
                x0=x0 - 0.5,
                x1=x1 + 0.5,
                fillcolor="rgba(245, 158, 11, 0.11)",
                line_width=0,
                layer="below",
                pattern_shape="/",
                pattern_fgcolor="rgba(251, 191, 36, 0.35)",
                annotation_text="INFERRED",
                annotation_position="top left",
                annotation_font=dict(color="#fbbf24", size=10),
            )
            fig.add_vline(x=x0 - 0.5, line_width=1.5, line_dash="dot", line_color="#ef4444")

    # Shaded 95% uncertainty band across inferred points (subtle overall band + bold on inferred)
    inf_x, inf_hi, inf_lo = [], [], []
    for i, p in enumerate(provs):
        if p == "INFERRED":
            inf_x.append(steps[i])
            inf_hi.append(highs[i])
            inf_lo.append(lows[i])
        else:
            if inf_x:
                fig.add_trace(
                    go.Scatter(
                        x=inf_x + inf_x[::-1],
                        y=inf_hi + inf_lo[::-1],
                        fill="toself",
                        fillcolor="rgba(251, 191, 36, 0.22)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="95% CI (Inferred)",
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                inf_x, inf_hi, inf_lo = [], [], []
    if inf_x:
        fig.add_trace(
            go.Scatter(
                x=inf_x + inf_x[::-1],
                y=inf_hi + inf_lo[::-1],
                fill="toself",
                fillcolor="rgba(251, 191, 36, 0.22)",
                line=dict(color="rgba(0,0,0,0)"),
                name="95% CI (Inferred)",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Split OBSERVED (solid) vs INFERRED (dashed)
    obs_y = [vals[i] if provs[i] == "OBSERVED" else None for i in range(len(steps))]
    inf_y = [vals[i] if provs[i] == "INFERRED" else None for i in range(len(steps))]

    # Connect boundary step so dashed trace meets solid trace cleanly
    for i in range(1, len(steps)):
        if provs[i] == "INFERRED" and provs[i - 1] == "OBSERVED":
            inf_y[i - 1] = vals[i - 1]
        elif provs[i] == "OBSERVED" and provs[i - 1] == "INFERRED":
            obs_y[i - 1] = vals[i - 1]

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=obs_y,
            mode="lines",
            name="OBSERVED (solid)",
            line=dict(color=color, width=2.6, dash="solid"),
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=inf_y,
            mode="lines",
            name="INFERRED (dashed)",
            line=dict(color="#fbbf24", width=2.6, dash="dash"),
            connectgaps=False,
        )
    )

    # Show raw corrupted sensor values as faint dots when degraded (so judges can see noise/drift/lies rejected)
    corrupted_x = [steps[i] for i in range(len(steps)) if provs[i] == "INFERRED" and obs_raw[i] is not None]
    corrupted_y = [obs_raw[i] for i in range(len(steps)) if provs[i] == "INFERRED" and obs_raw[i] is not None]
    if corrupted_x:
        fig.add_trace(
            go.Scatter(
                x=corrupted_x,
                y=corrupted_y,
                mode="markers",
                name="Rejected Corrupted Raw",
                marker=dict(color="#ef4444", size=4, opacity=0.55),
            )
        )

    cur_prov = provs[-1] if provs else "OBSERVED"
    fig.update_layout(
        title=dict(
            text=f"{mod.upper()} — {feat_label}  [{cur_prov}]",
            font=dict(size=13, color="#f8fafc"),
            x=0.02,
        ),
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        font=dict(color="#cbd5e1", size=11),
        height=235,
        margin=dict(l=38, r=16, t=34, b=26),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
        xaxis=dict(gridcolor="#1e293b", zeroline=False),
        yaxis=dict(gridcolor="#1e293b", zeroline=False),
    )
    return fig


def render_analytics_tab(metrics_payload: Dict[str, Any]) -> None:
    ev = metrics_payload.get("evaluation", {})
    if not ev:
        st.info("Run `python -m backend.evaluate` to populate full benchmark and ablation analytics.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Baselines vs. SenseFusion (Multi-Failure Stress Episode)")
        base = ev.get("baselines_under_failures", {})
        if base:
            labels = ["Zero-Fill + RF", "Mean-Fill + RF", "Last-Value-Hold + RF", "SenseFusion (Ours)"]
            accs = [
                base["zero_fill_rf"]["accuracy"] * 100,
                base["mean_fill_rf"]["accuracy"] * 100,
                base["last_value_hold_rf"]["accuracy"] * 100,
                base["sensefusion"]["accuracy"] * 100,
            ]
            colors = ["#475569", "#64748b", "#94a3b8", "#10b981"]
            fig = go.Figure(go.Bar(x=labels, y=accs, marker_color=colors, text=[f"{a:.1f}%" for a in accs], textposition="outside"))
            fig.update_layout(
                yaxis=dict(title="Accuracy (%)", range=[0, 108], gridcolor="#1e293b"),
                paper_bgcolor="#111827",
                plot_bgcolor="#0f172a",
                font=dict(color="#e2e8f0"),
                height=320,
                margin=dict(t=20, b=30, l=40, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Ablation Study (1-Missing & 2-Missing Accuracy)")
        abl = ev.get("ablations", {})
        if abl:
            variants = list(abl.keys())
            one_miss = [abl[v]["single_missing_avg_acc"] * 100 for v in variants]
            two_miss = [abl[v]["double_missing_avg_acc"] * 100 for v in variants]
            fig = go.Figure(
                data=[
                    go.Bar(name="Avg 1-Missing (%)", x=variants, y=one_miss, marker_color="#38bdf8"),
                    go.Bar(name="Avg 2-Missing (%)", x=variants, y=two_miss, marker_color="#a78bfa"),
                ]
            )
            fig.update_layout(
                barmode="group",
                yaxis=dict(title="Accuracy (%)", range=[0, 105], gridcolor="#1e293b"),
                paper_bgcolor="#111827",
                plot_bgcolor="#0f172a",
                font=dict(color="#e2e8f0"),
                height=320,
                margin=dict(t=20, b=30, l=40, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Reliability Calibration Curve (Isotonic)")
        rc = metrics_payload.get("reliability_curve", {})
        if rc and rc.get("mean_predicted"):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal y=x", line=dict(dash="dash", color="#64748b")))
            fig.add_trace(
                go.Scatter(
                    x=rc["mean_predicted"],
                    y=rc["mean_empirical"],
                    mode="lines+markers",
                    name="SenseFusion Calibrated",
                    line=dict(color="#10b981", width=3),
                )
            )
            fig.update_layout(
                xaxis=dict(title="Predicted Reliability", range=[0, 1], gridcolor="#1e293b"),
                yaxis=dict(title="Empirical Signal Usefulness", range=[0, 1], gridcolor="#1e293b"),
                paper_bgcolor="#111827",
                plot_bgcolor="#0f172a",
                font=dict(color="#e2e8f0"),
                height=300,
                margin=dict(t=20, b=40, l=40, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("95% Uncertainty Coverage & Detection Latency")
        cal = metrics_payload.get("calibration", ev.get("calibration", {}))
        det = ev.get("detection", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("Pre-Calib Coverage", f"{cal.get('pre_calibration_empirical', 0.0):.1%}")
        m2.metric("Post-Calib Coverage", f"{cal.get('post_calibration_empirical', 0.0):.1%}", delta="Target 95.0%")
        m3.metric("Clean False Alarm Rate", f"{det.get('false_alarm_rate', 0.0):.2%}")

        if det.get("detection_latency_steps"):
            st.markdown("**Detection Latency (Steps from Failure Onset to Flag)**")
            lat_df = [{"Failure Mode": k, "Latency (steps)": v} for k, v in det["detection_latency_steps"].items()]
            st.dataframe(lat_df, use_container_width=True, hide_index=True)

    st.subheader("Subset Accuracy Matrix (Proving Cross-Modal Synergy)")
    sub = ev.get("subset_metrics", {})
    if sub:
        rows = []
        for k, v in sub.items():
            rmse_str = ", ".join(
                f"{m}:{val:.2f}σ" for m, val in v.get("recon_rmse", {}).items() if not m.endswith("_phys")
            )
            rows.append({"Subset": k, "Accuracy": f"{v['accuracy']:.1%}", "Recon RMSE": rmse_str or "—"})
        st.dataframe(rows, use_container_width=True, hide_index=True)


# --- Sidebar Controls ---
with st.sidebar:
    st.title("🛰️ SenseFusion Control")
    st.caption("Honest Multimodal Intelligence")

    live_stream = st.toggle("Live Stream (5 Hz)", value=True)
    show_gt = st.toggle("Show Ground Truth (Judge Mode)", value=True)

    col_step1, col_step2, col_rst = st.columns(3)
    if col_step1.button("Step +1"):
        api_post("/tick?steps=1")
    if col_step2.button("Step +10"):
        api_post("/tick?steps=10")
    if col_rst.button("Reset"):
        api_post("/reset")
        st.rerun()

    st.divider()
    st.subheader("3-Minute Demo Scenarios")
    if st.button("1️⃣ Camera Blackout (40 steps)", use_container_width=True):
        api_post("/scenario/cam_blackout")
    if st.button("2️⃣ Mic Noise + Vib Loss (UNCERTAIN)", use_container_width=True):
        api_post("/scenario/mic_noise_then_vib_loss")
    if st.button("3️⃣ Double Outage (Cam + Vib)", use_container_width=True):
        api_post("/scenario/double_failure")
    if st.button("4️⃣ Adversarial Lying Camera", use_container_width=True):
        api_post("/scenario/adversarial_cam_lie")
    if st.button("5️⃣ Temp Drift & Offset Recovery", use_container_width=True):
        api_post("/scenario/drift_and_recover")

    st.divider()
    st.subheader("Manual Failure Injection")
    inj_mod = st.selectbox("Modality", ["camera", "audio", "vibration", "temperature"])
    inj_mode = st.selectbox("Failure Mode", ["dropout", "flatline", "noise_flood", "drift", "stuck", "adversarial_lie"])
    inj_dur = st.slider("Duration (steps)", min_value=10, max_value=120, value=40, step=5)
    c_inj, c_res = st.columns(2)
    if c_inj.button("Inject Failure", type="primary", use_container_width=True):
        api_post("/fail", {"modality": inj_mod, "mode": inj_mode, "duration": inj_dur, "delay": 0})
    if c_res.button("Restore Sensor", use_container_width=True):
        api_post("/restore", {"modality": inj_mod})

# --- Fetch Current Data ---
try:
    if live_stream:
        tick_resp = api_post("/tick?steps=2")
    else:
        tick_resp = api_get("/history?limit=160")
        tick_resp["latest"] = tick_resp["history"][-1] if tick_resp.get("history") else api_get("/state")
except Exception as exc:
    st.error(f"Cannot reach SenseFusion backend at `{API_URL}`: {exc}")
    st.info("Start the backend via `./run.sh` or `uvicorn backend.main:app --port 8000`.")
    st.stop()

latest: Dict[str, Any] = tick_resp["latest"]
history: List[Dict[str, Any]] = tick_resp.get("history", [])
audits: List[Dict[str, Any]] = tick_resp.get("audits", [])
events: List[Dict[str, Any]] = tick_resp.get("events", [])

tab_live, tab_eval = st.tabs(["📡 Live Sensor Fusion & Provenance", "📊 Benchmarks, Ablations & Calibration"])

with tab_live:
    # 1. Provenance & Action-Gating Banner
    ps = latest.get("provenance_summary", {})
    gates = latest.get("action_gates", {})
    estop = gates.get("emergency_stop", {})
    inspect = gates.get("flag_for_inspection", {})

    obs_list = ", ".join(m.upper() for m in ps.get("observed", [])) or "NONE"
    inf_list = ", ".join(m.upper() for m in ps.get("inferred", [])) or "NONE"
    estop_badge = "🔓 UNLOCKED" if estop.get("allowed") else "🔒 LOCKED"
    estop_color = "#10b981" if estop.get("allowed") else "#ef4444"
    insp_badge = "✅ ALLOWED" if inspect.get("allowed") else "⏸️ HELD"

    st.markdown(
        f"""
        <div class="sf-banner">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <strong style="font-size:16px; color:#f8fafc;">PROVENANCE CONTRACT</strong>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <span style="color:#6ee7b7; font-weight:600;">{ps.get('observed_count', 0)} OBSERVED ({obs_list})</span>
                    &nbsp;+&nbsp;
                    <span style="color:#fbbf24; font-weight:600;">{ps.get('inferred_count', 0)} INFERRED ({inf_list})</span>
                </div>
                <div>
                    <span style="color:{estop_color}; font-weight:700;">Emergency Stop: {estop_badge}</span>
                    <span style="color:#94a3b8; font-size:12px;"> ({estop.get('reason', '')})</span>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <span style="color:#93c5fd; font-weight:600;">Flag Inspection: {insp_badge}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Four Modality Status Cards
    card_cols = st.columns(4)
    per_mod = latest.get("per_modality", {})
    for idx, mod in enumerate(["camera", "audio", "vibration", "temperature"]):
        st_m = per_mod.get(mod, {})
        m_state = st_m.get("state", "OK")
        rel = float(st_m.get("reliability", 1.0))
        reason = st_m.get("reason", "Nominal")
        on_prob = st_m.get("on_probation", False)
        prov = latest["reconstructed"][mod]["provenance"]

        badge_cls = "badge-ok" if m_state == "OK" else ("badge-deg" if m_state == "DEGRADED" else "badge-miss")
        prob_html = '<span class="sf-badge badge-prob">PROBATION</span>' if on_prob else ""
        prov_color = "#6ee7b7" if prov == "OBSERVED" else "#fbbf24"

        with card_cols[idx]:
            st.markdown(
                f"""
                <div class="sf-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong style="font-size:15px;">{mod.upper()}</strong>
                        <div><span class="sf-badge {badge_cls}">{m_state}</span>{prob_html}</div>
                    </div>
                    <div style="margin-top:8px; font-size:12px; color:#94a3b8;">
                        Reliability: <strong style="color:#f8fafc;">{rel:.2f}</strong>
                        &nbsp;|&nbsp;
                        Output: <strong style="color:{prov_color};">{prov}</strong>
                    </div>
                    <div style="margin-top:6px; font-size:12px; color:#cbd5e1; min-height:32px;">{reason}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(rel, 0.0), 1.0))

    # 3. Main Charts + Hidden State Panel
    left_col, right_col = st.columns([2.2, 1.0])

    with left_col:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fk, fl = PRIMARY_FEATURES["camera"]
            st.plotly_chart(build_modality_chart(history, "camera", fk, fl), use_container_width=True)
        with r1c2:
            fk, fl = PRIMARY_FEATURES["audio"]
            st.plotly_chart(build_modality_chart(history, "audio", fk, fl), use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            fk, fl = PRIMARY_FEATURES["vibration"]
            st.plotly_chart(build_modality_chart(history, "vibration", fk, fl), use_container_width=True)
        with r2c2:
            fk, fl = PRIMARY_FEATURES["temperature"]
            st.plotly_chart(build_modality_chart(history, "temperature", fk, fl), use_container_width=True)

    with right_col:
        st.markdown("### Hidden Machine State")
        pred_label = latest.get("state_label", "normal_load")
        entropy = float(latest.get("entropy", 0.0))
        probs = latest.get("state_probs", {})

        if pred_label == "UNCERTAIN":
            st.markdown(
                f"""
                <div style="background:#334155; border:2px solid #94a3b8; border-radius:10px; padding:12px; text-align:center;">
                    <div style="font-size:12px; color:#cbd5e1;">SYSTEM REFUSES TO BLUFF</div>
                    <div style="font-size:24px; font-weight:800; color:#f8fafc;">UNCERTAIN</div>
                    <div style="font-size:12px; color:#cbd5e1;">Normalized Entropy: {entropy:.2f} &gt; 0.60</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.metric("Predicted State", pred_label.upper(), delta=f"Entropy {entropy:.2f}")

        if show_gt and latest.get("true_state"):
            gt = latest["true_state"]
            match_txt = "MATCH" if pred_label == gt else ("HONEST REFUSAL" if pred_label == "UNCERTAIN" else "MISMATCH")
            st.caption(f"Judge Ground Truth: **{gt.upper()}** ({match_txt}) | Step `{latest['step']}`")

        # Probability bar chart
        states_ordered = list(probs.keys())
        p_vals = [probs[s] * 100 for s in states_ordered]
        bar_colors = ["#64748b" if pred_label == "UNCERTAIN" else ("#10b981" if s == pred_label else "#334155") for s in states_ordered]
        pfig = go.Figure(
            go.Bar(
                x=p_vals,
                y=states_ordered,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.0f}%" for v in p_vals],
                textposition="auto",
            )
        )
        pfig.update_layout(
            xaxis=dict(range=[0, 105], title="Probability (%)", gridcolor="#1e293b"),
            paper_bgcolor="#111827",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0", size=11),
            height=220,
            margin=dict(l=10, r=15, t=10, b=30),
        )
        st.plotly_chart(pfig, use_container_width=True)

        # Entropy gauge
        st.markdown(f"**Normalized Entropy (`0.60` Refusal Threshold):** `{entropy:.2f}`")
        st.progress(min(max(entropy, 0.0), 1.0))

        # AI Thought Bubble
        st.markdown(
            f'<div class="sf-thought"><strong>AI Reasoning:</strong> {latest.get("narrative", "")}</div>',
            unsafe_allow_html=True,
        )

        # Real-time Latency Budget
        lat = latest.get("latency_ms", {})
        if lat:
            st.caption(
                f"Latency Budget: Total **{lat.get('total', 0):.1f} ms** "
                f"(Health {lat.get('health', 0):.1f} | Fusion+MC {lat.get('fusion_uncertainty', 0):.1f} | Recal {lat.get('recalibration', 0):.1f})"
            )

    # 4. Recalibration Audit Card & Timeline
    st.divider()
    ac1, ac2 = st.columns([1.2, 1.0])
    with ac1:
        st.subheader("🔄 Recalibration Self-Audits (When Sensors Return)")
        if audits:
            latest_audit = audits[-1]
            st.markdown(
                f"""
                <div class="sf-audit">
                    <strong>Latest Recovery Audit — {latest_audit['modality'].upper()}</strong><br/>
                    Outage steps <code>{latest_audit['outage_start']}..{latest_audit['outage_end']}</code>
                    ({latest_audit['steps_inferred']} steps inferred) &rarr;
                    <strong>RMSE: {latest_audit['rmse']:.2f}σ</strong> |
                    <strong>{latest_audit['interval_coverage']:.0%}</strong> fell inside the 95% confidence band |
                    Worst feature: <code>{latest_audit['worst_feature']}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(list(reversed(audits[-6:])), use_container_width=True, hide_index=True)
        else:
            st.info("No completed recovery audits yet. Inject a failure or run Scenario 1, then wait or restore the sensor to trigger a self-audit!")

    with ac2:
        st.subheader("📜 Provenance & Recovery Event Timeline")
        if events:
            st.dataframe(list(reversed(events[-10:])), use_container_width=True, hide_index=True)
        else:
            st.caption("All modalities nominal since startup.")

with tab_eval:
    try:
        metrics_payload = api_get("/metrics")
        render_analytics_tab(metrics_payload)
    except Exception as exc:
        st.warning(f"Could not load metrics: {exc}")

if live_stream:
    time.sleep(0.35)
    st.rerun()
