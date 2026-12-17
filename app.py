from datetime import date
import hashlib
import io
import json
import os

import pandas as pd
from PIL import Image
import streamlit as st

from compare import compare_scans
from database import DEFAULT_DB, delete_scan, get_all_patients, get_patient_scans, init_db, save_scan
from grayscale import pil_to_png_bytes
from model import ChestXrayModel
from report import generate_comparison_pdf
from validator import validate_xray

st.set_page_config(
    page_title="Chest X-ray Assistant",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;
        color: #0F172A;
    }
    .stApp {
        background:
            radial-gradient(1000px 480px at 5% -10%, rgba(79, 70, 229, 0.12), transparent 60%),
            radial-gradient(900px 460px at 100% 0%, rgba(6, 182, 212, 0.10), transparent 55%),
            #F6F8FC;
        background-attachment: fixed;
    }
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }
    h1, h2, h3, h4 {
        font-family: "Sora", "Plus Jakarta Sans", sans-serif;
        letter-spacing: -0.02em;
        color: #0F172A;
    }

    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.25rem;
        background: linear-gradient(125deg, #0F172E 0%, #312E81 52%, #0E7490 100%);
        box-shadow: 0 20px 48px rgba(30, 41, 92, 0.24);
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.32rem 0.78rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #E0E7FF;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }
    .hero-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22D3EE;
        box-shadow: 0 0 10px rgba(34, 211, 238, 0.9);
    }
    .hero h1 {
        color: #FFFFFF;
        margin: 0.75rem 0 0.4rem;
        font-size: 2.15rem;
        line-height: 1.15;
    }
    .hero p {
        max-width: 720px;
        margin: 0;
        color: #CBD5E1;
        font-size: 0.96rem;
        line-height: 1.55;
    }
    .hero-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1rem;
    }
    .chip {
        display: inline-flex;
        align-items: center;
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: #E2E8F0;
        font-size: 0.78rem;
        font-weight: 600;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 6px;
        width: fit-content;
        padding: 5px;
        border-radius: 999px;
        background: #E8EDF8;
        border: 1px solid #DCE3F1;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        height: auto;
        padding: 8px 18px;
        border-radius: 999px;
        background: transparent;
        border: none;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] p {
        font-size: 0.92rem;
        font-weight: 700;
        color: #475569;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background: #FFFFFF;
        box-shadow: 0 6px 16px rgba(49, 46, 129, 0.14);
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
        color: #312E81;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none;
    }

    .section-head {
        margin: 1.15rem 0 0.65rem;
    }
    .eyebrow {
        margin: 0 0 0.2rem;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: #4F46E5;
    }
    .section-head h3 {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 700;
    }
    .section-note {
        margin: 0.25rem 0 0;
        color: #64748B;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    .metric-card {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid #E2E8F2;
        border-radius: 16px;
        padding: 1rem 1.15rem 0.95rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.5rem;
    }
    .metric-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
    }
    .metric-label {
        margin: 0.1rem 0 0.35rem;
        font-size: 0.71rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #64748B;
    }
    .metric-value {
        margin: 0;
        font-family: "Sora", "Plus Jakarta Sans", sans-serif;
        font-size: 1.4rem;
        font-weight: 800;
        line-height: 1.2;
        color: #0F172A;
    }
    .metric-note {
        margin: 0.3rem 0 0;
        font-size: 0.82rem;
        color: #64748B;
    }

    .banner {
        display: flex;
        gap: 0.9rem;
        align-items: flex-start;
        padding: 0.95rem 1.1rem;
        border-radius: 14px;
        margin: 0.5rem 0 1rem;
        border: 1px solid;
    }
    .banner-icon {
        flex: 0 0 34px;
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .banner-icon svg {
        width: 18px;
        height: 18px;
    }
    .banner-title {
        margin: 0;
        font-size: 0.98rem;
        font-weight: 800;
    }
    .banner-text {
        margin: 0.18rem 0 0;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .banner-success { background: #ECFDF5; border-color: #BBF7D0; }
    .banner-success .banner-icon { background: #D1FAE5; color: #047857; }
    .banner-success .banner-title { color: #065F46; }
    .banner-success .banner-text { color: #166534; }

    .banner-danger { background: #FEF2F2; border-color: #FECDD3; }
    .banner-danger .banner-icon { background: #FFE4E6; color: #BE123C; }
    .banner-danger .banner-title { color: #9F1239; }
    .banner-danger .banner-text { color: #881337; }

    .banner-warning { background: #FFFBEB; border-color: #FDE68A; }
    .banner-warning .banner-icon { background: #FEF3C7; color: #B45309; }
    .banner-warning .banner-title { color: #92400E; }
    .banner-warning .banner-text { color: #78350F; }

    .banner-info { background: #EFF6FF; border-color: #C7D2FE; }
    .banner-info .banner-icon { background: #E0E7FF; color: #4338CA; }
    .banner-info .banner-title { color: #3730A3; }
    .banner-info .banner-text { color: #3730A3; }

    .empty-state {
        text-align: center;
        background: #FFFFFF;
        border: 1px dashed #CBD5E1;
        border-radius: 18px;
        padding: 2rem 1.4rem;
        margin: 0.5rem 0 1rem;
    }
    .empty-state h3 {
        margin: 0 0 0.35rem;
        font-size: 1.1rem;
    }
    .empty-state p {
        max-width: 560px;
        margin: 0 auto;
        font-size: 0.92rem;
        color: #64748B;
        line-height: 1.55;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF;
        border: 1.5px dashed #C7D2FE;
        border-radius: 16px;
        padding: 1rem;
    }
    .stButton > button[kind="primary"],
    .stDownloadButton > button {
        background: linear-gradient(135deg, #4F46E5, #0891B2);
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] p,
    .stDownloadButton > button p {
        color: #FFFFFF;
    }
    div[data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid #E2E8F2;
    }
    div[data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F2;
        border-radius: 14px;
    }
    .footer-note {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F2;
        text-align: center;
        font-size: 0.84rem;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_SINGLE_PATH = os.path.join("samples", "00000001_001.png")
SAMPLE_FOLLOWUP_PATH = os.path.join("samples", "00000001_002.png")
METRICS_PATH = os.path.join("weights", "test_metrics.csv")
CONFIG_PATH = os.path.join("weights", "thresholds.json")

FRIENDLY_STATUS = {"Improved": "Better", "Worsened": "Worse", "Stable": "Stable (<5 pts)"}
FRIENDLY_CONFIDENCE = {
    "Normal": "Clear",
    "Low Confidence - Review Recommended": "Borderline (40–60%)",
}
OVERALL_TEXT = {
    "Overall Worsening Detected": "Overall Worsening Detected",
    "Overall Improvement Detected": "Overall Improvement Detected",
    "Mixed Progression - Clinical Review Needed": "Mixed Progression — Review Recommended",
    "Clinically Stable Across All Pathologies": "Clinically Stable Across All Conditions",
}

BANNER_ICONS = {
    "success": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
    "danger": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
    "warning": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
    "info": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/></svg>',
}


def friendly(name):
    return str(name).replace("_", " ")


@st.cache_resource(show_spinner=False)
def load_model():
    return ChestXrayModel()


@st.cache_data(show_spinner=False)
def load_model_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_test_metrics():
    if not os.path.exists(METRICS_PATH):
        return pd.DataFrame()
    return pd.read_csv(METRICS_PATH)


@st.cache_data(show_spinner=False)
def predict_from_bytes(image_bytes):
    engine = load_model()
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return engine.predict(pil_img)


@st.cache_data(show_spinner=False)
def heatmap_bytes_from_bytes(image_bytes, target_pathology):
    engine = load_model()
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    overlay_img, used_pathology = engine.generate_heatmap(pil_img, target_pathology)
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    return buf.getvalue(), used_pathology


def read_file_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def bytes_key(data):
    return hashlib.md5(data).hexdigest()[:10]


def banner(title, text, kind="info"):
    icon = BANNER_ICONS.get(kind, BANNER_ICONS["info"])
    st.markdown(
        f'<div class="banner banner-{kind}"><div class="banner-icon">{icon}</div>'
        f'<div><p class="banner-title">{title}</p><p class="banner-text">{text}</p></div></div>',
        unsafe_allow_html=True,
    )


def section_header(eyebrow, title, note=""):
    note_html = f'<p class="section-note">{note}</p>' if note else ""
    st.markdown(
        f'<div class="section-head"><p class="eyebrow">{eyebrow}</p>'
        f"<h3>{title}</h3>{note_html}</div>",
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    note_html = f'<p class="metric-note">{note}</p>' if note else ""
    st.markdown(
        f'<div class="metric-card"><p class="metric-label">{label}</p>'
        f'<p class="metric-value">{value}</p>{note_html}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title, text):
    st.markdown(
        f'<div class="empty-state"><h3>{title}</h3><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def status_kind(text):
    lowered = text.lower()
    if "worsening" in lowered or "worsened" in lowered:
        return "danger"
    if "improvement" in lowered or "improved" in lowered:
        return "success"
    if "mixed" in lowered:
        return "warning"
    return "info"


def build_score_dataframe(probabilities, thresholds=None, metrics_df=None):
    auc_map = {}
    if metrics_df is not None and not metrics_df.empty:
        auc_map = dict(zip(metrics_df["Pathology"], metrics_df["ROC_AUC"]))

    rows = []
    for name, score in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        score_val = round(float(score), 1)
        thresh_pct = round(float(thresholds.get(name, 0.5)) * 100.0, 1) if thresholds else 50.0
        if score_val >= 50.0:
            tier = "Primary (>=50%)"
        elif (float(score) / 100.0) >= float(thresholds.get(name, 0.5) if thresholds else 0.5):
            tier = "Threshold Alert"
        else:
            tier = "Low"

        row = {
            "Condition": friendly(name),
            "Model Score (%)": score_val,
            "ROC Threshold (%)": thresh_pct,
            "Signal Level": tier,
        }
        if name in auc_map:
            row["Model ROC-AUC"] = round(float(auc_map[name]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def show_score_table(probabilities, thresholds=None, metrics_df=None):
    frame = build_score_dataframe(probabilities, thresholds, metrics_df)
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Model Score (%)": st.column_config.ProgressColumn(
                "Model Score (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
            ),
            "ROC Threshold (%)": st.column_config.NumberColumn("ROC Threshold (%)", format="%.1f%%"),
            "Model ROC-AUC": st.column_config.NumberColumn("Model ROC-AUC", format="%.3f"),
        },
    )


def comparison_table(rows):
    frame = pd.DataFrame(rows).rename(
        columns={
            "Pathology": "Condition",
            "Baseline (%)": "Before (%)",
            "Follow-up (%)": "After (%)",
            "Change (%)": "Change (pts)",
            "Status": "Trend",
            "Confidence": "Score Band",
        }
    )
    frame["Condition"] = frame["Condition"].map(friendly)
    frame["Trend"] = frame["Trend"].map(lambda value: FRIENDLY_STATUS.get(value, value))
    frame["Score Band"] = frame["Score Band"].map(lambda value: FRIENDLY_CONFIDENCE.get(value, value))
    frame["Change (pts)"] = frame["Change (pts)"].map(lambda value: f"{value:+.1f}")
    return frame


def show_comparison_summary(summary):
    text = (
        f"{summary['improved_count']} improved, {summary['worsened_count']} worsened, "
        f"{summary['stable_count']} stable (<5 pt shift)."
    )
    if summary["top_change"]:
        change = summary["top_change"]
        text += f" Largest shift: {friendly(change['Pathology'])} ({change['Change (%)']:+.1f} pts)."
    banner(OVERALL_TEXT.get(summary["overall_status"], summary["overall_status"]), text, status_kind(summary["overall_status"]))

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Improved", summary["improved_count"], "Dropped by >= 5 pts")
    with col2:
        metric_card("Worsened", summary["worsened_count"], "Increased by >= 5 pts")
    with col3:
        metric_card("Stable", summary["stable_count"], "Changed by < 5 pts")


def get_high_confidence_labels(probabilities, cutoff=50.0):
    return [
        label
        for label, score in sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        if float(score) >= cutoff
    ]


st.markdown(
    """
    <div class="hero">
        <span class="hero-badge"><span class="hero-dot"></span>DenseNet-121 · NIH ChestX-ray14</span>
        <h1>Chest X-ray Assistant</h1>
        <p>Evaluate single chest X-rays, compare before &amp; after scans of the same patient, and inspect Grad-CAM++ attention maps. Built for model validation and research support.</p>
        <div class="hero-chips">
            <span class="chip">14 Thoracic Conditions</span>
            <span class="chip">Grad-CAM++ Visual Maps</span>
            <span class="chip">Before &amp; After Diff + PDF</span>
            <span class="chip">Local-Only SQLite History</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

cfg = load_model_config()
metrics_df = load_test_metrics()
thresholds_map = {k: float(v) for k, v in cfg["thresholds"].items()}
all_labels = cfg["labels"]

tabs = st.tabs([
    "Single X-ray",
    "Before & After Compare",
    "Local Patient History",
    "Accuracy & Validation",
])

# ==============================================================================
# TAB 1: SINGLE X-RAY
# ==============================================================================
with tabs[0]:
    section_header(
        "Single Scan",
        "Check one chest X-ray",
        "Upload a grayscale chest X-ray (PNG/JPG) or try the built-in NIH sample with known ground-truth labels.",
    )

    up_col, sample_col = st.columns([3, 1])
    single_file = up_col.file_uploader(
        "Upload chest X-ray (PNG or JPG)",
        type=["png", "jpg", "jpeg"],
        key="single_file",
    )
    with sample_col:
        st.write("")
        st.write("")
        if os.path.exists(SAMPLE_SINGLE_PATH):
            if st.button("Load built-in sample", width="stretch", key="btn_load_single_sample"):
                st.session_state["use_single_sample"] = True
            if st.session_state.get("use_single_sample"):
                if st.button("Clear sample", width="stretch", key="btn_clear_single_sample"):
                    st.session_state["use_single_sample"] = False

    single_bytes = None
    single_name = None
    sample_truth = None

    if single_file is not None:
        st.session_state["use_single_sample"] = False
        single_bytes = single_file.getvalue()
        single_name = single_file.name
    elif st.session_state.get("use_single_sample") and os.path.exists(SAMPLE_SINGLE_PATH):
        single_bytes = read_file_bytes(SAMPLE_SINGLE_PATH)
        single_name = "00000001_001.png (NIH Sample)"
        sample_truth = "Cardiomegaly + Emphysema (NIH ChestX-ray14 Patient #1, Follow-up #1)"

    if single_bytes is None:
        empty_state(
            "Upload an X-ray or load the built-in sample",
            "No Patient ID is needed to run an analysis. You can optionally save results locally afterward.",
        )
    else:
        valid, message, gray_img = validate_xray(single_bytes)
        if not valid:
            banner("Image is not a chest X-ray", message, "danger")
        else:
            if "converted to grayscale" in message.lower():
                banner("Tinted X-ray Converted to Grayscale", message, "info")
            if sample_truth:
                banner("Built-in Ground Truth Loaded", f"Official dataset label for this image: {sample_truth}.", "info")

            analysis_bytes = pil_to_png_bytes(gray_img)

            try:
                with st.spinner("Running DenseNet-121 inference..."):
                    result = predict_from_bytes(analysis_bytes)
            except Exception as error:
                st.error(f"Model error: {error}")
                st.stop()

            probs = result["probabilities"]
            high_findings = get_high_confidence_labels(probs, cutoff=50.0)
            threshold_alerts = result["detected"]
            top_name = friendly(result["top_pathology"])

            if high_findings:
                banner(
                    "Primary Findings (>= 50% confidence)",
                    f"Strongest signals: {', '.join(friendly(n) for n in high_findings)}. Compare against the Grad-CAM++ map below.",
                    "danger",
                )
            elif threshold_alerts:
                banner(
                    "Sensitive Threshold Alerts Only (All scores < 50%)",
                    f"No condition exceeded 50%, though {len(threshold_alerts)} crossed sensitive ROC screening cutoffs "
                    f"({', '.join(friendly(n) for n in threshold_alerts)}). Check the table below before treating low percentages as positive.",
                    "warning",
                )
            else:
                banner(
                    "No Elevated Findings",
                    "All 14 condition scores are below 50% and below screening thresholds. Not a standalone medical diagnosis.",
                    "success",
                )

            c1, c2, c3 = st.columns(3)
            with c1:
                metric_card("Top Prediction", top_name, "Highest model score")
            with c2:
                metric_card("Top Score", f"{result['top_probability']:.1f}%", "Calibrated probability")
            with c3:
                metric_card(
                    "Primary (>=50%) / Alerts",
                    f"{len(high_findings)} / {len(threshold_alerts)}",
                    "High-confidence vs. ROC cutoffs",
                )

            section_header(
                "Visual Inspection",
                "Original X-ray vs. Grad-CAM++ Attention Map",
                "Choose any condition to see which lung/chest region drove that score.",
            )
            focus_pathology = st.selectbox(
                "Inspect Grad-CAM++ heat map for:",
                options=sorted(all_labels, key=lambda lbl: probs.get(lbl, 0.0), reverse=True),
                format_func=lambda lbl: f"{friendly(lbl)} ({probs.get(lbl, 0.0):.1f}%)",
                key=f"single_focus_{bytes_key(single_bytes)}",
            )

            with st.spinner(f"Generating Grad-CAM++ map for {friendly(focus_pathology)}..."):
                heat_png, used_pathology = heatmap_bytes_from_bytes(analysis_bytes, focus_pathology)

            img_cols = st.columns(2)
            img_cols[0].image(analysis_bytes, caption=f"Grayscale X-ray — {single_name}", width="stretch")
            img_cols[1].image(
                heat_png,
                caption=f"Grad-CAM++ Focus: {friendly(used_pathology)} ({probs.get(used_pathology, 0.0):.1f}%)",
                width="stretch",
            )

            section_header(
                "Scores",
                "All 14 Condition Scores",
                "Primary (>=50%) indicates strong probability. Threshold Alert means the score crossed that condition's sensitive ROC cutoff.",
            )
            show_score_table(probs, thresholds_map, metrics_df)

            with st.expander("Save this scan to Local Patient History (optional)"):
                st.caption(
                    f"Optional: saves only the scores and scan date to your local SQLite file (`{DEFAULT_DB}`) "
                    "so you can track this patient across future visits. Raw images are not saved."
                )
                save_cols = st.columns([2, 1, 1])
                single_patient = save_cols[0].text_input("Patient ID (e.g., P001 or John_D)", key="single_patient")
                single_date = save_cols[1].date_input("Scan date", value=date.today(), key="single_date")
                save_cols[2].write("")
                save_cols[2].write("")
                if save_cols[2].button("Save Locally", type="primary", width="stretch", key="btn_save_single"):
                    if not single_patient.strip():
                        st.warning("Enter a Patient ID first.")
                    else:
                        save_scan(
                            single_patient,
                            str(single_date),
                            single_name,
                            probs,
                            result["top_pathology"],
                            result["top_probability"],
                        )
                        st.success(f"Saved scan for '{single_patient.strip()}' in local `{DEFAULT_DB}`.")

# ==============================================================================
# TAB 2: BEFORE & AFTER COMPARE
# ==============================================================================
with tabs[1]:
    section_header(
        "Longitudinal Comparison",
        "Compare Before & After X-rays of the Same Person",
        "Upload an earlier scan (before treatment/surgery) and a newer follow-up scan to measure what improved or worsened.",
    )

    sample_pair_available = os.path.exists(SAMPLE_SINGLE_PATH) and os.path.exists(SAMPLE_FOLLOWUP_PATH)
    if sample_pair_available:
        pair_cols = st.columns([3, 1])
        pair_cols[0].caption(
            "Want to test before/after comparison right now? Load the built-in NIH longitudinal pair from the same patient "
            "(Follow-up #1: Cardiomegaly + Emphysema → Follow-up #2: Cardiomegaly + Effusion)."
        )
        if pair_cols[1].button("Load built-in before/after pair", width="stretch", key="btn_load_pair_sample"):
            st.session_state["use_pair_sample"] = True

    upload_cols = st.columns(2)
    baseline_file = upload_cols[0].file_uploader(
        "Earlier (Before) X-ray", type=["png", "jpg", "jpeg"], key="baseline_file"
    )
    followup_file = upload_cols[1].file_uploader(
        "Newer (After) X-ray", type=["png", "jpg", "jpeg"], key="followup_file"
    )

    base_bytes = None
    follow_bytes = None
    base_name = None
    follow_name = None
    pair_truth = None

    if baseline_file is not None and followup_file is not None:
        st.session_state["use_pair_sample"] = False
        base_bytes = baseline_file.getvalue()
        follow_bytes = followup_file.getvalue()
        base_name = baseline_file.name
        follow_name = followup_file.name
    elif st.session_state.get("use_pair_sample") and sample_pair_available:
        base_bytes = read_file_bytes(SAMPLE_SINGLE_PATH)
        follow_bytes = read_file_bytes(SAMPLE_FOLLOWUP_PATH)
        base_name = "00000001_001.png (Earlier)"
        follow_name = "00000001_002.png (Newer)"
        pair_truth = (
            "Same patient (NIH Patient #1, 58M): Before = Cardiomegaly + Emphysema → "
            "After = Cardiomegaly + Effusion."
        )

    if base_bytes is None or follow_bytes is None:
        empty_state(
            "Two scans needed for comparison",
            "Upload both an Earlier (before) and Newer (after) chest X-ray, or click 'Load built-in before/after pair' above.",
        )
    else:
        base_ok, base_msg, base_gray = validate_xray(base_bytes)
        follow_ok, follow_msg, follow_gray = validate_xray(follow_bytes)

        if not base_ok:
            banner("Earlier image is not a chest X-ray", base_msg, "danger")
        if not follow_ok:
            banner("Newer image is not a chest X-ray", follow_msg, "danger")

        if base_ok and follow_ok:
            if "converted to grayscale" in base_msg.lower() or "converted to grayscale" in follow_msg.lower():
                banner(
                    "Tinted X-ray Converted to Grayscale",
                    "One or both tinted X-rays were automatically converted to grayscale before analysis.",
                    "info",
                )
            if pair_truth:
                banner("Built-in Same-Patient Pair Loaded", pair_truth, "info")

            base_analysis_bytes = pil_to_png_bytes(base_gray)
            follow_analysis_bytes = pil_to_png_bytes(follow_gray)

            try:
                with st.spinner("Analyzing both X-rays..."):
                    base_res = predict_from_bytes(base_analysis_bytes)
                    follow_res = predict_from_bytes(follow_analysis_bytes)
                    rows, summary = compare_scans(base_res["probabilities"], follow_res["probabilities"])
            except Exception as error:
                st.error(f"Comparison failed: {error}")
                st.stop()

            show_comparison_summary(summary)

            section_header(
                "Side-by-Side Visuals",
                "Before vs. After Scans & Grad-CAM++",
                "Compare either each scan's top finding or lock both heat maps to the same condition.",
            )
            heatmap_mode_options = ["Each scan's top finding"] + [
                f"Lock both to: {friendly(r['Pathology'])} ({r['Change (%)']:+.1f} pts)" for r in rows
            ]
            pair_hash = f"{bytes_key(base_bytes)}_{bytes_key(follow_bytes)}"
            chosen_mode = st.selectbox("Grad-CAM++ target:", heatmap_mode_options, key=f"pair_mode_{pair_hash}")

            if chosen_mode == "Each scan's top finding":
                base_target = base_res["top_pathology"]
                follow_target = follow_res["top_pathology"]
            else:
                idx = heatmap_mode_options.index(chosen_mode) - 1
                locked = rows[idx]["Pathology"]
                base_target = locked
                follow_target = locked

            with st.spinner("Generating Grad-CAM++ overlays..."):
                base_heat_png, base_used = heatmap_bytes_from_bytes(base_analysis_bytes, base_target)
                follow_heat_png, follow_used = heatmap_bytes_from_bytes(follow_analysis_bytes, follow_target)

            view_tabs = st.tabs(["Grad-CAM++ Heat Maps", "Grayscale X-rays"])
            with view_tabs[0]:
                hcols = st.columns(2)
                hcols[0].image(
                    base_heat_png,
                    caption=f"Before — {friendly(base_used)} ({base_res['probabilities'][base_used]:.1f}%)",
                    width="stretch",
                )
                hcols[1].image(
                    follow_heat_png,
                    caption=f"After — {friendly(follow_used)} ({follow_res['probabilities'][follow_used]:.1f}%)",
                    width="stretch",
                )
            with view_tabs[1]:
                ocols = st.columns(2)
                ocols[0].image(base_analysis_bytes, caption=f"Before — {base_name}", width="stretch")
                ocols[1].image(follow_analysis_bytes, caption=f"After — {follow_name}", width="stretch")

            section_header(
                "Changes",
                "All 14 Condition Shifts (Sorted by Largest Change)",
                "Note: Shifts where both Before and After scores stay very low (e.g. <15%) are usually minor background noise.",
            )
            st.dataframe(comparison_table(rows), hide_index=True, width="stretch")

            with st.expander("Export PDF Report or Save Both Scans Locally (optional)"):
                meta_cols = st.columns(3)
                compare_patient = meta_cols[0].text_input(
                    "Patient ID / Label (optional)", value="", placeholder="e.g., P001", key="compare_patient"
                )
                baseline_date = meta_cols[1].date_input("Before scan date", value=date.today(), key="baseline_date")
                followup_date = meta_cols[2].date_input("After scan date", value=date.today(), key="followup_date")

                act_cols = st.columns(2)
                try:
                    base_heat_pil = Image.open(io.BytesIO(base_heat_png))
                    follow_heat_pil = Image.open(io.BytesIO(follow_heat_png))
                    pdf_bytes = generate_comparison_pdf(
                        output_path=None,
                        patient_id=compare_patient.strip() or "Anonymous",
                        baseline_date=str(baseline_date),
                        followup_date=str(followup_date),
                        baseline_heatmap=base_heat_pil,
                        followup_heatmap=follow_heat_pil,
                        comparison_rows=rows,
                        overall_summary=summary,
                        baseline_focus=friendly(base_used),
                        followup_focus=friendly(follow_used),
                    )
                    act_cols[0].download_button(
                        "Download PDF Comparison Report",
                        data=bytes(pdf_bytes),
                        file_name=f"comparison_{compare_patient.strip() or 'patient'}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                except Exception as error:
                    act_cols[0].error(f"PDF error: {error}")

                if act_cols[1].button("Save both scans to local history", type="primary", width="stretch", key="btn_save_pair"):
                    if not compare_patient.strip():
                        st.warning("Enter a Patient ID above to save to local history.")
                    else:
                        save_scan(
                            compare_patient,
                            str(baseline_date),
                            base_name,
                            base_res["probabilities"],
                            base_res["top_pathology"],
                            base_res["top_probability"],
                        )
                        save_scan(
                            compare_patient,
                            str(followup_date),
                            follow_name,
                            follow_res["probabilities"],
                            follow_res["top_pathology"],
                            follow_res["top_probability"],
                        )
                        st.success(f"Saved both scans for '{compare_patient.strip()}' to local `{DEFAULT_DB}`.")

# ==============================================================================
# TAB 3: LOCAL PATIENT HISTORY
# ==============================================================================
with tabs[2]:
    section_header(
        "Local Records",
        "Saved Patient History",
        "Optional longitudinal log stored locally on this computer.",
    )
    banner(
        "How Patient History Works (Local Only)",
        f"Everything here is saved strictly on your local disk in `{DEFAULT_DB}` (SQLite) — nothing is sent to a server, "
        "and raw X-ray images are not stored. It lets you save scores from past visits under a Patient ID so you can track "
        "trends over time without re-uploading older scans.",
        "info",
    )

    init_db()
    patients = get_all_patients()

    if not patients:
        empty_state(
            "No saved patient records yet",
            "Analyze a scan in 'Single X-ray' or 'Before & After Compare' and use the optional Save section at the bottom if you want to keep a record.",
        )
    else:
        patient = st.selectbox("Select Patient ID", patients, key="history_patient")
        scans = get_patient_scans(patient)

        if not scans:
            empty_state("No scans found", "This patient has no stored scans.")
        else:
            latest = scans[-1]
            m1, m2, m3 = st.columns(3)
            with m1:
                metric_card("Saved Visits", str(len(scans)), f"Patient: {patient}")
            with m2:
                metric_card("Latest Top Finding", friendly(latest["top_pathology"]), latest["scan_date"])
            with m3:
                metric_card("Latest Top Score", f"{latest['top_probability']:.1f}%", "Calibrated score")

            history_frame = pd.DataFrame(
                [
                    {
                        "Visit Date": scan["scan_date"],
                        "Image Name": scan["image_name"],
                        "Top Finding": friendly(scan["top_pathology"]),
                        "Top Score (%)": round(scan["top_probability"], 1),
                        "Saved At": scan["created_at"],
                    }
                    for scan in scans
                ]
            )
            st.dataframe(
                history_frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "Top Score (%)": st.column_config.ProgressColumn(
                        "Top Score (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                    )
                },
            )

            if len(scans) >= 2:
                section_header("Trend", "Score Trajectory Across Saved Visits")
                top_conditions = sorted(
                    all_labels,
                    key=lambda lbl: max(s["probabilities"].get(lbl, 0.0) for s in scans),
                    reverse=True,
                )[:5]
                selected_trend = st.multiselect(
                    "Conditions to plot",
                    options=all_labels,
                    default=top_conditions,
                    format_func=friendly,
                    key="history_trend_conditions",
                )
                if selected_trend:
                    chart_rows = []
                    for idx, scan in enumerate(scans, start=1):
                        point = {"Visit": f"{idx}. {scan['scan_date']}"}
                        for lbl in selected_trend:
                            point[friendly(lbl)] = scan["probabilities"].get(lbl, 0.0)
                        chart_rows.append(point)
                    chart_df = pd.DataFrame(chart_rows).set_index("Visit")
                    st.line_chart(chart_df)

            scan_labels = {
                scan["id"]: f"{scan['scan_date']} — {scan['image_name']} ({friendly(scan['top_pathology'])} {scan['top_probability']:.1f}%)"
                for scan in scans
            }

            with st.expander("Inspect a single saved visit"):
                selected_id = st.selectbox(
                    "Choose visit",
                    list(scan_labels),
                    format_func=lambda sid: scan_labels[sid],
                    key="history_scan",
                )
                selected = next(scan for scan in scans if scan["id"] == selected_id)
                show_score_table(selected["probabilities"], thresholds_map, metrics_df)

            if len(scans) >= 2:
                with st.expander("Compare two saved visits"):
                    left_col, right_col = st.columns(2)
                    scan_ids = list(scan_labels)
                    left_id = left_col.selectbox(
                        "Earlier visit",
                        scan_ids,
                        index=0,
                        format_func=lambda sid: scan_labels[sid],
                        key="history_left",
                    )
                    right_id = right_col.selectbox(
                        "Newer visit",
                        scan_ids,
                        index=len(scan_ids) - 1,
                        format_func=lambda sid: scan_labels[sid],
                        key="history_right",
                    )
                    if left_id == right_id:
                        st.info("Select two different visits to compare.")
                    else:
                        left_scan = next(scan for scan in scans if scan["id"] == left_id)
                        right_scan = next(scan for scan in scans if scan["id"] == right_id)
                        saved_rows, saved_summary = compare_scans(
                            left_scan["probabilities"], right_scan["probabilities"]
                        )
                        show_comparison_summary(saved_summary)
                        st.dataframe(comparison_table(saved_rows), hide_index=True, width="stretch")

            with st.expander("Delete a saved record"):
                delete_id = st.selectbox(
                    "Record to delete",
                    list(scan_labels),
                    format_func=lambda sid: scan_labels[sid],
                    key="history_delete",
                )
                if st.button("Delete selected record", width="stretch", key="btn_delete_scan"):
                    delete_scan(delete_id)
                    st.success("Record deleted.")
                    st.rerun()

# ==============================================================================
# TAB 4: ACCURACY & VALIDATION GUIDE
# ==============================================================================
with tabs[3]:
    section_header(
        "Model Benchmarks & Validation",
        "How Accurate Is This Model & How to Validate It",
        "Real evaluation metrics from weights/thresholds.json and weights/test_metrics.csv, plus tips for testing with online X-rays.",
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        metric_card("Architecture", "DenseNet-121", "14-label chest X-ray classifier")
    with k2:
        metric_card(
            "Test Mean ROC-AUC",
            f"{cfg.get('test_mean_auc', 0.0):.4f}",
            f"Val AUC: {cfg.get('best_val_mean_auc', 0.0):.4f}",
        )
    with k3:
        metric_card("Temperature", f"{cfg.get('temperature', 1.0):.4f}", "Sigmoid calibration factor")

    banner(
        "Why You Might See Unexpected 'Threshold Alerts' on Internet X-rays",
        "The ROC thresholds in thresholds.json are tuned for high sensitivity on imbalanced training data "
        "(for example, Hernia has a cutoff of 1.1% and Cardiomegaly 7.9%). That means a low score like 9% Hernia still triggers "
        "a 'Threshold Alert' even when the model is 91% sure Hernia is absent! When validating against a website's diagnosis, "
        "focus on the Top Prediction and Model Score (%) (>= 50%), not low-percentage threshold alerts.",
        "warning",
    )

    if not metrics_df.empty:
        section_header("Per-Condition Test Metrics", "Held-Out Test Set Performance (weights/test_metrics.csv)")
        display_metrics = metrics_df.copy()
        display_metrics["Pathology"] = display_metrics["Pathology"].map(friendly)
        display_metrics["Threshold (%)"] = (display_metrics["Threshold"] * 100.0).round(2)
        display_metrics = display_metrics[["Pathology", "ROC_AUC", "PR_AUC", "Brier", "Threshold (%)"]]
        display_metrics = display_metrics.sort_values("ROC_AUC", ascending=False)
        st.dataframe(display_metrics, hide_index=True, width="stretch")

    section_header("Checklist for Validating With Internet X-rays", "Why external images sometimes mismatch")
    st.markdown(
        """
        1. **Download the raw image — don't take a webpage screenshot**: Screenshots with white margins, browser UI, arrows, or `R`/`L` text annotations confuse DenseNet-121 (e.g., triggering false high `Mass` or `Nodule` scores).
        2. **Use frontal PA or AP chest X-rays**: This model was trained on frontal NIH ChestX-ray14 scans; lateral views, CT slices, or pediatric/cropped zooms are out-of-distribution.
        3. **Check the 14-label scope**: The model can only predict the 14 NIH labels (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Effusion`, `Emphysema`, `Fibrosis`, `Hernia`, `Infiltration`, `Mass`, `Nodule`, `Pleural Thickening`, `Pneumonia`, `Pneumothorax`). Conditions outside those 14 (e.g., tuberculosis, rib fracture, COVID-19 specifically) map onto related labels like `Infiltration` or `Consolidation`.
        4. **Where to find verified before & after X-rays of the same person**:
           - **NIH ChestX-ray14** (like Patient #1 in `samples/Data_Entry_2017.csv`, which has 112,120 labeled scans grouped by `Patient ID` and `Follow-up #`).
           - **Radiopaedia** (`radiopaedia.org`) — search cases with `"follow-up chest radiograph"` or `"post-treatment"` / `"post-drainage"` (download the clean radiograph image, not a screenshot).
           - **NIH Open-i** (`openi.nlm.nih.gov`) — filter by chest X-ray case reports that include baseline and follow-up radiographs.
        """
    )

st.markdown(
    '<div class="footer-note">For research and validation support only. Does not replace a qualified radiologist or clinical diagnosis.</div>',
    unsafe_allow_html=True,
)
