"""
streamlit_app.py — Streamlit frontend for Medical Imaging Screening Pipeline.
==============================================================================

Features:
  - Image upload (drag-and-drop or file picker)
  - Domain selection (bone / brain / skin)
  - Patient info form (sidebar)
  - YOLO + CLIP analysis
  - Report display (Full / English / Tamil tabs)
  - Download report as .txt

Usage:
    streamlit run streamlit_app.py
"""

import os
import uuid
import time
import threading
from datetime import date, datetime

import streamlit as st
from PIL import Image as PILImage
from ultralytics import YOLO

from config import DATASETS, CLIP_DEFAULTS
from report_generator import (
    PatientInfo,
    AIScreeningResult,
    generate_full_report,
    generate_english_report,
    generate_tamil_report,
)
from predict import (
    find_best_model,
    predict_detect,
    predict_classify,
    run_clip_explanation,
    CLIP_AVAILABLE,
)

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}

# ── YOLO model cache (persists across reruns via st.cache_resource) ──

@st.cache_resource(show_spinner=False)
def load_yolo_model(domain: str):
    """Load and cache the YOLO model for a given domain."""
    model_path = find_best_model(domain)
    if not model_path or not os.path.isfile(model_path):
        return None
    return YOLO(model_path)


# ── Page configuration ────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Medical Imaging Screening",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #2196F3;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: #1565C0;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #666;
        font-size: 0.95rem;
    }
    .stAlert { border-radius: 8px; }
    .report-box {
        font-family: 'Courier New', Courier, monospace;
        font-size: 0.85rem;
        white-space: pre-wrap;
        background-color: #fafafa;
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1.2rem;
        max-height: 600px;
        overflow-y: auto;
    }
    .summary-card {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏥 AI-Assisted Medical Imaging Screening</h1>
    <p>Upload a medical image → YOLO detection + CLIP explanation → Structured Report (English &amp; Tamil)</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR — Patient Info & Settings
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Settings")

    # Domain selection
    domain_labels = {k: f"{v['body_part']} ({v['imaging_modality']})" for k, v in DATASETS.items()}
    domain = st.selectbox(
        "Imaging Domain",
        options=list(DATASETS.keys()),
        format_func=lambda x: domain_labels[x],
        help="Select the type of medical image you are uploading.",
    )

    st.divider()
    st.header("👤 Patient Information")

    patient_id = st.text_input(
        "Patient ID",
        value="",
        placeholder="Auto-generated if empty",
    )
    age = st.number_input("Age", min_value=0, max_value=150, value=0, step=1)
    gender = st.selectbox("Gender", ["Not Specified", "Male", "Female", "Other"])

    st.divider()
    st.header("🔧 Analysis Options")

    conf_threshold = st.slider(
        "YOLO Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Minimum confidence score for YOLO detections.",
    )

    use_clip = st.checkbox(
        "Enable CLIP Explanation",
        value=False,
        help="Adds ~10–30s on CPU. Provides AI-generated natural language explanation.",
        disabled=not CLIP_AVAILABLE,
    )
    if not CLIP_AVAILABLE:
        st.caption("⚠️ open-clip-torch not installed.")

# ══════════════════════════════════════════════════════════════════════
#  MAIN AREA — Image Upload & Analysis
# ══════════════════════════════════════════════════════════════════════

uploaded_file = st.file_uploader(
    "Upload a Medical Image",
    type=list(ALLOWED_EXT),
    help="Drag-and-drop or browse. Supported: PNG, JPG, BMP, TIFF, WEBP.",
)

if uploaded_file is not None:
    # ── Show uploaded image ─────────────────────────────────────────
    image = PILImage.open(uploaded_file).convert("RGB")

    col_img, col_info = st.columns([1, 1])
    with col_img:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    with col_info:
        st.markdown("**File:** " + uploaded_file.name)
        st.markdown(f"**Size:** {image.size[0]} × {image.size[1]} px")
        st.markdown(f"**Domain:** {domain_labels[domain]}")
        st.markdown(f"**CLIP:** {'Enabled' if use_clip else 'Disabled'}")

    # ── Analyze button ──────────────────────────────────────────────
    if st.button("🔬 Analyze Image", type="primary", use_container_width=True):

        # Save uploaded file to disk (YOLO expects a file path)
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        unique_name = f"{uuid.uuid4().hex}.{ext}"
        image_path = os.path.join(UPLOAD_DIR, unique_name)
        image.save(image_path)

        cfg = DATASETS[domain]

        with st.spinner("Loading YOLO model..."):
            t0 = time.perf_counter()
            model = load_yolo_model(domain)
            load_time = time.perf_counter() - t0

        if model is None:
            st.error(
                f"No trained YOLO model found for **{domain}**. "
                f"Train first: `python train.py --domain {domain}`"
            )
        else:
            # ── YOLO prediction ────────────────────────────────────
            with st.spinner("Running YOLO prediction..."):
                t1 = time.perf_counter()
                if cfg["task"] == "detect":
                    condition, confidence, region, bbox = predict_detect(
                        model, image_path, conf_threshold, cfg
                    )
                else:
                    condition, confidence, region, bbox = predict_classify(
                        model, image_path, conf_threshold, cfg
                    )
                yolo_time = time.perf_counter() - t1

            if condition is None:
                condition = "No significant abnormality detected"
                confidence = 0.0
                region = "N/A"

            # ── CLIP explanation ───────────────────────────────────
            clip_text = None
            clip_data = None
            clip_time = 0.0
            if use_clip and CLIP_AVAILABLE and confidence > 0:
                with st.spinner("Running CLIP explanation (this may take 10–30s on CPU)..."):
                    t2 = time.perf_counter()
                    clip_data = run_clip_explanation(
                        image_path=image_path,
                        domain=domain,
                        yolo_class=condition,
                        yolo_confidence=confidence,
                        bbox=bbox,
                        clip_model=CLIP_DEFAULTS["model_name"],
                    )
                    clip_text = clip_data["explanation_text"]
                    clip_time = time.perf_counter() - t2

            # ── Build patient info & AI result ─────────────────────
            pid = patient_id.strip() or f"WEB-{uuid.uuid4().hex[:8].upper()}"
            patient = PatientInfo(
                patient_id=pid,
                age=age,
                gender=gender,
                imaging_modality=cfg["imaging_modality"],
                body_part=cfg["body_part"],
                date_of_examination=str(date.today()),
            )
            ai_result = AIScreeningResult(
                predicted_condition=condition,
                confidence_score=confidence,
                affected_region=region,
                clip_explanation=clip_text,
            )

            # ── Generate reports ───────────────────────────────────
            full_report = generate_full_report(patient, ai_result)
            english_report = generate_english_report(patient, ai_result)
            tamil_report = generate_tamil_report(patient, ai_result)

            # ── Save report ────────────────────────────────────────
            report_filename = f"report_{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            report_path = os.path.join(REPORT_DIR, report_filename)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(full_report)

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            #  RESULTS
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            st.success("Analysis complete!")

            # ── Summary metrics ────────────────────────────────────
            st.subheader("📊 Summary")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Condition", condition)
            m2.metric("Confidence", f"{confidence:.1f}%")
            m3.metric("Domain", cfg["body_part"])
            m4.metric("Modality", cfg["imaging_modality"])

            # ── Timing info ────────────────────────────────────────
            timing_parts = [
                f"Model load: {load_time:.2f}s",
                f"YOLO predict: {yolo_time:.2f}s",
            ]
            if clip_time > 0:
                timing_parts.append(f"CLIP explain: {clip_time:.2f}s")
            st.caption("⏱️ " + " | ".join(timing_parts))

            # ── CLIP details (if available) ────────────────────────
            if clip_data:
                with st.expander("🔍 CLIP Explanation Details", expanded=False):
                    c1, c2, c3 = st.columns(3)
                    c1.metric(
                        "Verification Score",
                        f"{clip_data['clip_verification_score']*100:.1f}%",
                    )
                    c2.metric(
                        "Abnormal Score",
                        f"{clip_data['clip_abnormal_score']*100:.1f}%",
                    )
                    c3.metric("Top Match", clip_data["clip_top_match"])

                    if clip_data.get("detail_scores"):
                        st.markdown("**Class Match Scores:**")
                        for cls, sc in clip_data["detail_scores"][:5]:
                            st.progress(
                                min(sc, 1.0),
                                text=f"{cls}: {sc*100:.1f}%",
                            )

            # ── Report tabs ────────────────────────────────────────
            st.subheader("📋 Medical Screening Report")
            tab_full, tab_en, tab_ta = st.tabs(
                ["📄 Full Report", "🇬🇧 English", "🇮🇳 Tamil"]
            )

            with tab_full:
                st.text(full_report)
            with tab_en:
                st.text(english_report)
            with tab_ta:
                st.text(tamil_report)

            # ── Download button ────────────────────────────────────
            st.download_button(
                label="📥 Download Full Report (.txt)",
                data=full_report,
                file_name=report_filename,
                mime="text/plain",
                use_container_width=True,
            )

            # Cleanup uploaded file
            try:
                os.remove(image_path)
            except OSError:
                pass

# ── Footer ────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.8rem;'>"
    "⚠️ AI screening tool for educational/research purposes only. "
    "Not a substitute for professional medical diagnosis.<br>"
    "Analysis Pipeline: YOLO Detection + CLIP Explanation"
    "</p>",
    unsafe_allow_html=True,
)
