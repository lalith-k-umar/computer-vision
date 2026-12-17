import os
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ─── Must be first Streamlit call ────────────────────────────────────────────
st.set_page_config(
    page_title="Bi-Causal | GAR Demo",
    page_icon="🏐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Page background ── */
    .stApp { background: #0f1117; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #161b27;
        border-right: 1px solid #1e2a3a;
    }

    /* ── Header banner ── */
    .hero {
        background: linear-gradient(135deg, #1a1f35 0%, #0d2137 60%, #0a3050 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 28px 32px 22px;
        margin-bottom: 24px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #e0f0ff;
        margin: 0 0 6px;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #6b8cad;
        margin: 0;
    }
    .paper-badge {
        display: inline-block;
        background: #1e3a5f;
        color: #58a8e8;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        padding: 3px 10px;
        border-radius: 20px;
        border: 1px solid #2a5580;
        margin-bottom: 10px;
    }

    /* ── Metric cards & Truncation fixes ── */
    [data-testid="stMetric"] {
        background: #161b27;
        border: 1px solid #1e2a3a;
        border-radius: 12px;
        padding: 16px 20px !important;
    }
    [data-testid="stMetricLabel"] { 
        color: #7e9bbd !important; 
        font-size: 0.76rem !important; 
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div { 
        color: #f1f7ff !important; 
        font-size: 1.25rem !important; 
        font-weight: 700 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: break-word !important;
        line-height: 1.35 !important;
    }

    /* ── Custom Rich Metric Cards ── */
    .metric-card {
        background: linear-gradient(180deg, #172033 0%, #101522 100%);
        border: 1px solid #1f2f47;
        border-radius: 14px;
        padding: 18px 20px;
        min-height: 125px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #2e4a73;
    }
    .metric-card.card-match {
        border: 1px solid rgba(46, 202, 122, 0.45);
        background: linear-gradient(180deg, rgba(46, 202, 122, 0.1) 0%, #101522 100%);
    }
    .metric-card.card-mismatch {
        border: 1px solid rgba(248, 113, 113, 0.45);
        background: linear-gradient(180deg, rgba(248, 113, 113, 0.1) 0%, #101522 100%);
    }
    .metric-title {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        color: #7e9bbd;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .metric-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.35;
        word-break: break-word;
        white-space: normal;
        margin: 4px 0 6px;
    }
    .metric-sub {
        font-size: 0.76rem;
        color: #627d9d;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 12px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.86rem;
        letter-spacing: 0.04em;
    }
    .status-pill.pill-match {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .status-pill.pill-mismatch {
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .mini-progress-bg {
        width: 100%;
        height: 6px;
        background: #1e2a3c;
        border-radius: 3px;
        overflow: hidden;
        margin: 4px 0;
    }
    .mini-progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #38bdf8, #3b82f6);
        border-radius: 3px;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        color: #4a7fa5;
        text-transform: uppercase;
        margin: 20px 0 10px;
    }

    /* ── Divider ── */
    .divider {
        height: 1px;
        background: linear-gradient(90deg, #1e2a3a 0%, #2a4060 50%, #1e2a3a 100%);
        margin: 22px 0;
    }

    /* ── Prediction badge ── */
    .pred-badge {
        display: inline-block;
        background: linear-gradient(90deg, #0d4f8c, #1272c3);
        color: #e0f0ff;
        font-size: 1.1rem;
        font-weight: 700;
        padding: 8px 20px;
        border-radius: 8px;
        letter-spacing: 0.04em;
    }
    .match-ok  { color: #2eca7a; font-weight: 700; }
    .match-bad { color: #f06060; font-weight: 700; }

    /* ── Player table rows ── */
    [data-testid="stDataFrame"] { background: #161b27 !important; border-radius: 10px; }

    /* ── Streamlit default overrides ── */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        background: linear-gradient(135deg, #1272c3, #0d4f8c);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.6rem 1rem;
        transition: opacity .2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* ── Sidebar inputs ── */
    .stTextInput input, .stSelectbox select {
        background: #1a2235 !important;
        border-color: #1e3a5f !important;
        color: #c8d8e8 !important;
        border-radius: 8px !important;
    }
    .stSelectbox [data-baseweb="select"] {
        background: #1a2235 !important;
        border-color: #1e3a5f !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Constants ───────────────────────────────────────────────────────────────
DEFAULT_CKPT = "checkpoints/Bi-Causal-Mamba-2026-10-24T22-34-17Z@73@94.16604338070307_model_best.pth"
DEFAULT_DATA = "/home/s_divya2/GroupActivity/data/volleyball"

GROUP_ACTIVITY_ICONS = {
    'r_set':      '🖐 Set (Right)',
    'l_set':      '🖐 Set (Left)',
    'r_spike':    '⚡ Spike (Right)',
    'l_spike':    '⚡ Spike (Left)',
    'r_pass':     '👐 Pass (Right)',
    'l_pass':     '👐 Pass (Left)',
    'r_winpoint': '🏆 Win Point (Right)',
    'l_winpoint': '🏆 Win Point (Left)',
}


# ─── Cached Model Loader ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⏳  Loading Bi-Causal model weights…")
def load_engine(ckpt_path, data_dir):
    # Add repo root to Python path so local modules resolve correctly
    import sys, os
    repo = os.path.dirname(os.path.abspath(__file__))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from inference import BiCausalInference
    engine = BiCausalInference(checkpoint_path=ckpt_path, dataset_dir=data_dir)
    engine.get_dataset(split='test')
    return engine


# ─── App ─────────────────────────────────────────────────────────────────────
def main():
    # ── Hero Banner ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <div class="paper-badge">CVPR 2024 · Official Implementation</div>
        <div class="hero-title">🏐 Bi-Causal Group Activity Recognition</div>
        <p class="hero-sub">
            Bidirectional causality between Human Relations (HRs) and
            Human–Object Interactions (HOIs) — Volleyball Dataset Demo
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        ckpt_path = st.text_input("Checkpoint (.pth) path", value=DEFAULT_CKPT)
        data_dir  = st.text_input("Volleyball dataset root", value=DEFAULT_DATA)

        ckpt_ok = os.path.exists(ckpt_path)
        data_ok = os.path.exists(data_dir)

        if not ckpt_ok:
            st.error("Checkpoint file not found.")
        if not data_ok:
            st.error("Dataset directory not found.")

        if not (ckpt_ok and data_ok):
            st.stop()

        # Load model
        try:
            engine = load_engine(ckpt_path, data_dir)
        except Exception as e:
            st.error(f"Failed to load model:\n\n`{e}`")
            st.stop()

        dataset = engine.get_dataset()
        clips   = dataset.clips

        st.markdown("---")
        st.markdown(f"**📋 Test clips available:** `{len(clips)}`")
        st.markdown("**Test set videos:** 4 · 5 · 9")

        st.markdown("### 🎬 Select Clip")
        clip_labels  = [f"📹 Video {v}  ·  Clip {c}" for v, c in clips]
        selected_lbl = st.selectbox("Test clip", clip_labels, label_visibility="collapsed")
        sel_idx = clip_labels.index(selected_lbl)
        sel_video, sel_clip = clips[sel_idx]

        run_pressed = st.button("🚀  Run Bi-Causal Analysis", type="primary")

    # ── Run inference ─────────────────────────────────────────────────────────
    need_run = run_pressed or "last_result" not in st.session_state

    if need_run:
        with st.spinner("Running bidirectional causal forward pass…"):
            try:
                result = engine.predict_clip(sel_video, sel_clip)
            except Exception as e:
                st.error(f"Inference error: `{e}`")
                st.stop()

            st.session_state["last_result"]  = result
            st.session_state["last_video"]   = sel_video
            st.session_state["last_clip"]    = sel_clip

            # Annotated video / GIF
            from visualize import create_annotated_video
            os.makedirs("demo_outputs", exist_ok=True)
            out_mp4 = os.path.join("demo_outputs", f"{sel_video}_{sel_clip}.mp4")
            out_gif = os.path.join("demo_outputs", f"{sel_video}_{sel_clip}.gif")
            try:
                create_annotated_video(
                    dataset_dir=data_dir,
                    video_id=sel_video,
                    clip_id=sel_clip,
                    inference_result=result,
                    tdata=dataset.tdata,
                    output_mp4_path=out_mp4,
                    output_gif_path=out_gif,
                    fps=4
                )
                st.session_state["out_mp4"] = out_mp4
                st.session_state["out_gif"] = out_gif
            except Exception as e:
                st.session_state["out_mp4"] = None
                st.session_state["out_gif"] = None
                st.warning(f"Video render skipped (no frame images): `{e}`")

    result = st.session_state.get("last_result")
    if not result:
        st.info("Select a clip from the sidebar and press **Run**.")
        return

    # ── Top Metric Cards ─────────────────────────────────────────────────────
    gt = result["gt_group_activity"]
    pr = result["group_activity"]
    conf = result["group_confidence"] * 100
    is_match = pr.lower() == gt.lower()

    pred_label = GROUP_ACTIVITY_ICONS.get(pr, pr.upper())
    gt_label   = GROUP_ACTIVITY_ICONS.get(gt, gt.upper())
    conf_qual  = "Certain (≥95%)" if conf >= 95 else ("High (≥75%)" if conf >= 75 else ("Moderate" if conf >= 50 else "Low"))

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🎯 Predicted Activity</div>
            <div class="metric-val">{pred_label}</div>
            <div class="metric-sub">Class: <code>{pr}</code></div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">📊 Model Confidence</div>
            <div class="metric-val" style="color: #38bdf8;">{conf:.1f}%</div>
            <div class="mini-progress-bg">
                <div class="mini-progress-fill" style="width: {min(max(conf, 0.0), 100.0):.1f}%;"></div>
            </div>
            <div class="metric-sub">{conf_qual}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🏷️ Ground Truth</div>
            <div class="metric-val">{gt_label}</div>
            <div class="metric-sub">Annotation: <code>{gt}</code></div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        if is_match:
            st.markdown("""
            <div class="metric-card card-match">
                <div class="metric-title">✔️ Verification</div>
                <div>
                    <span class="status-pill pill-match">✅ EXACT MATCH</span>
                </div>
                <div class="metric-sub" style="color: #34d399;">Model matches ground truth</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card card-mismatch">
                <div class="metric-title">⚠️ Verification</div>
                <div>
                    <span class="status-pill pill-mismatch">❌ MISMATCH</span>
                </div>
                <div class="metric-sub" style="color: #f87171;">Differs from annotation</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Middle: Video + Probability Chart ────────────────────────────────────
    vid_col, chart_col = st.columns([1.2, 1], gap="large")

    with vid_col:
        st.markdown('<p class="section-header">🎥 Annotated Clip Frames</p>', unsafe_allow_html=True)
        gif_path = st.session_state.get("out_gif")
        mp4_path = st.session_state.get("out_mp4")

        if gif_path and os.path.exists(gif_path):
            st.image(gif_path,
                     caption=f"Video {sel_video} · Clip {sel_clip}  —  10 frames @ 4 fps",
                     use_container_width=True)
        elif mp4_path and os.path.exists(mp4_path):
            st.video(mp4_path)
        else:
            st.info("📂 Frame images not found — no video overlay rendered.\n\n"
                    "Predictions above are still valid; only the visualization requires local frame files.")

    with chart_col:
        st.markdown('<p class="section-header">📈 Group Activity Confidence</p>', unsafe_allow_html=True)
        probs = result["group_probabilities"]
        labels = [GROUP_ACTIVITY_ICONS.get(k, k) for k in probs]
        values = [v * 100 for v in probs.values()]
        colors = ["#1272c3" if k == pr else "#1e3a5f" for k in probs]

        fig = go.Figure(go.Bar(
            x=values,
            y=labels,
            orientation='h',
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in values],
            textposition='outside',
            textfont=dict(color="#c8d8e8", size=11),
        ))
        fig.update_layout(
            xaxis=dict(range=[0, 105], showgrid=False, zeroline=False,
                       tickfont=dict(color="#6b8cad"), title=dict(text="Confidence (%)", font=dict(color="#6b8cad"))),
            yaxis=dict(showgrid=False, tickfont=dict(color="#c8d8e8")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=10, t=10, b=10),
            height=330,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Bottom: Player Action Roster ─────────────────────────────────────────
    st.markdown('<p class="section-header">👥 Individual Player Action Roster (12 Players)</p>',
                unsafe_allow_html=True)

    gt_acts = result.get("gt_player_actions", [])
    rows = []
    for p in result["player_actions"]:
        pid = p["player_id"] - 1
        gt_act = gt_acts[pid] if pid < len(gt_acts) else "N/A"
        match_sym = "✅" if p["action"].lower() == gt_act.lower() else "—"
        rows.append({
            "Player":             f"#{p['player_id']}",
            "Predicted Action":   p["action"].capitalize(),
            "Confidence":         f"{p['confidence']*100:.1f}%",
            "Ground Truth":       gt_act.capitalize(),
            "Match":              match_sym,
        })

    df = pd.DataFrame(rows)

    # Highlight matched rows
    def _style_row(row):
        if row["Match"] == "✅":
            return ["background-color: #0a2a18; color: #c8d8e8"] * len(row)
        return [""] * len(row)

    styled = df.style.apply(_style_row, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True, height=430)


if __name__ == "__main__":
    main()
