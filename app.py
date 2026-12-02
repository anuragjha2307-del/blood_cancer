"""
HemaScan AI — Interactive Blood Cancer (Leukemia / ALL) Screening Web Application
Multimodal Clinical AI combining Microscopic Blood Cell Vision (ResNet18 / Grad-CAM)
with Complete Blood Count (CBC) Blood Report Analysis (Ensemble Machine Learning).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from config import (
    BLOOD_REPORT_MODEL_PATH,
    CBC_FEATURE_METADATA,
    CBC_FEATURES,
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_PATH,
    SAMPLES_REPORTS_DIR,
)
from model import load_checkpoint, predict_with_gradcam
from multimodal_fusion import (
    evaluate_blood_report_biomarkers,
    fuse_multimodal_predictions,
    load_blood_report_model,
    predict_blood_report,
)
from pdf_report_parser import parse_pdf_blood_report


st.set_page_config(
    page_title="HemaScan AI | Blood Cancer Classification",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #312e81 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .prediction-card {
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    }
    .card-normal {
        background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 100%);
        border-left: 6px solid #10b981;
    }
    .card-leukemic {
        background: linear-gradient(180deg, #fef2f2 0%, #ffffff 100%);
        border-left: 6px solid #ef4444;
    }
    .diag-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .badge-normal {
        background-color: #d1fae5;
        color: #065f46;
    }
    .badge-leukemic {
        background-color: #fee2e2;
        color: #991b1b;
    }
    .badge-warning {
        background-color: #fef3c7;
        color: #92400e;
    }
    .badge-critical {
        background-color: #fee2e2;
        color: #991b1b;
        font-weight: bold;
    }
    .diag-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0.15rem 0 0.35rem 0;
    }
    .conf-track {
        width: 100%;
        height: 12px;
        background-color: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.5rem 0 0.35rem 0;
    }
    .conf-fill-normal {
        height: 100%;
        background: linear-gradient(90deg, #10b981, #059669);
        border-radius: 999px;
    }
    .conf-fill-leukemic {
        height: 100%;
        background: linear-gradient(90deg, #f97316, #dc2626);
        border-radius: 999px;
    }
    .modality-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }
    .disclaimer-box {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #78350f;
        font-size: 0.86rem;
        margin-top: 0.75rem;
    }
    .status-tag {
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        display: inline-block;
    }
    .tag-normal { background: #dcfce7; color: #166534; }
    .tag-warning { background: #fef9c3; color: #854d0e; }
    .tag-critical { background: #fee2e2; color: #991b1b; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained deep learning vision model...")
def get_loaded_vision_model(checkpoint_path_str: str):
    ckpt_path = Path(checkpoint_path_str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = load_checkpoint(ckpt_path, device=device)
    return model, metadata, device


@st.cache_resource(show_spinner="Loading trained blood report model...")
def get_loaded_blood_report_bundle(model_path_str: str):
    return load_blood_report_model(Path(model_path_str))


def list_sample_reports(reports_dir: Path = SAMPLES_REPORTS_DIR) -> List[Path]:
    if not reports_dir.exists():
        return []
    valid_exts = {".pdf", ".json", ".csv"}
    return sorted(p for p in reports_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts)


def render_sidebar() -> Tuple[bool, float, Optional[int]]:
    with st.sidebar:
        st.markdown("## 🔬 Grad-CAM Settings")
        show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)
        gradcam_alpha = st.slider(
            "Heatmap Overlay Opacity",
            min_value=0.15,
            max_value=0.80,
            value=0.45,
            step=0.05,
            disabled=not show_gradcam,
        )
        gradcam_target_option = st.selectbox(
            "Attribution Target Class",
            options=["Predicted Class", "Leukemic (ALL Blast)", "Normal (Healthy)"],
            disabled=not show_gradcam,
        )
        target_idx_map = {
            "Predicted Class": None,
            "Normal (Healthy)": 0,
            "Leukemic (ALL Blast)": 1,
        }
        gradcam_target_idx = target_idx_map[gradcam_target_option]

    return show_gradcam, gradcam_alpha, gradcam_target_idx


def render_prediction_card(result: Dict, title_prefix: str = "") -> None:
    pred_class = result["predicted_class"]
    is_leukemic = pred_class == "leukemic"
    confidence_pct = result["confidence"] * 100.0
    probs = result["probabilities"]

    card_cls = "card-leukemic" if is_leukemic else "card-normal"
    badge_cls = "badge-leukemic" if is_leukemic else "badge-normal"
    fill_cls = "conf-fill-leukemic" if is_leukemic else "conf-fill-normal"
    badge_label = "Positive Leukemic Blast Screen" if is_leukemic else "Healthy / Normal Cell Screen"

    display_name = result.get("predicted_display", pred_class.title())
    if title_prefix:
        display_name = f"{title_prefix}: {display_name}"

    st.markdown(
        f"""
        <div class="prediction-card {card_cls}">
            <span class="diag-badge {badge_cls}">{badge_label}</span>
            <div class="diag-title">{display_name}</div>
            <div style="font-size:0.95rem; color:#334155;">
                Diagnostic Confidence: <strong>{confidence_pct:.2f}%</strong>
            </div>
            <div class="conf-track">
                <div class="{fill_cls}" style="width: {min(max(confidence_pct, 0.0), 100.0):.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    p_normal = probs.get("normal", 0.0) * 100.0
    p_leukemic = probs.get("leukemic", 0.0) * 100.0
    with col_a:
        st.metric("Normal (Healthy) Probability", f"{p_normal:.2f}%")
        st.progress(min(max(probs.get("normal", 0.0), 0.0), 1.0))
    with col_b:
        st.metric("Leukemic (ALL Blast) Probability", f"{p_leukemic:.2f}%")
        st.progress(min(max(probs.get("leukemic", 0.0), 0.0), 1.0))


def render_biomarkers_table(biomarkers: List[Dict[str, Any]]) -> None:
    """Render patient hematology CBC biomarker findings in an organized clinical table."""
    if not biomarkers:
        return

    st.markdown("#### 🩸 Complete Blood Count (CBC) Parameters & Lab Flags")
    table_rows = []
    for b in biomarkers:
        status_label = b["status"]
        if b["badge_color"] == "critical":
            status_html = f"<span class='status-tag tag-critical'>⚠️ {status_label}</span>"
        elif b["badge_color"] == "warning":
            status_html = f"<span class='status-tag tag-warning'>⚠️ {status_label}</span>"
        else:
            status_html = f"<span class='status-tag tag-normal'>✓ {status_label}</span>"

        table_rows.append(
            {
                "Biomarker": b["name"],
                "Patient Value": f"{b['value']} {b['unit']}".strip(),
                "Reference Range": b["ref_range"],
                "Clinical Assessment": status_html,
            }
        )

    df_display = pd.DataFrame(table_rows)
    st.write(df_display.to_html(escape=False, index=False), unsafe_allow_html=True)


def parse_blood_report_file(file_obj) -> Optional[Dict[str, Any]]:
    """Parse uploaded PDF, JSON, or CSV blood report file into a dictionary of CBC parameters."""
    if file_obj is None:
        return None
    try:
        filename = file_obj.name.lower()
        if filename.endswith(".pdf"):
            data = parse_pdf_blood_report(file_obj.read())
            return data
        elif filename.endswith(".json"):
            data = json.load(file_obj)
            if isinstance(data, list) and len(data) > 0:
                data = data[0]
            return data
        elif filename.endswith(".csv"):
            df = pd.read_csv(file_obj)
            if not df.empty:
                return df.iloc[0].to_dict()
    except Exception as exc:
        st.error(f"Error parsing blood report file: {exc}")
    return None


def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🩸 HemaScan AI — Blood Cancer (Leukemia) Clinical Screening</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Load Vision AI Model
    vision_loaded = MODEL_PATH.is_file()
    vision_model = None
    vision_meta = None
    device = None

    if vision_loaded:
        try:
            vision_model, vision_meta, device = get_loaded_vision_model(str(MODEL_PATH))
        except Exception as exc:
            st.error(f"Failed to load vision checkpoint `{MODEL_PATH}`: {exc}")
            vision_loaded = False

    # 2. Load Blood Report Model
    report_loaded = BLOOD_REPORT_MODEL_PATH.is_file()
    report_bundle = None
    if report_loaded:
        try:
            report_bundle = get_loaded_blood_report_bundle(str(BLOOD_REPORT_MODEL_PATH))
        except Exception as exc:
            st.warning(f"Failed to load blood report model `{BLOOD_REPORT_MODEL_PATH}`: {exc}")
            report_loaded = False

    show_gradcam, gradcam_alpha, gradcam_target_idx = render_sidebar()

    # ==================== STEP 1: Microscopic Cell Image Upload ====================
    st.markdown("### 1. Microscopic Blood Cell Smear Image")
    col_upload_left, col_upload_right = st.columns([3, 2])

    with col_upload_left:
        uploaded_image_file = st.file_uploader(
            "Drag and drop a microscopic blood smear cell image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            help="Upload a cropped single white blood cell microscopic image (e.g., from C-NMC 2019).",
        )

    pil_image: Optional[Image.Image] = None
    image_source_name: Optional[str] = None

    if uploaded_image_file is not None:
        pil_image = Image.open(uploaded_image_file).convert("RGB")
        image_source_name = uploaded_image_file.name

    with col_upload_right:
        if pil_image is not None:
            st.image(
                pil_image.resize((140, 140), Image.Resampling.LANCZOS),
                caption=f"Selected Cell: {image_source_name}",
                width=140,
            )
        else:
            st.caption("No image selected yet. (Upload above).")

    # ==================== STEP 2: Attach Blood Report / CBC ====================
    st.markdown("### 2. Attach Complete Blood Count (CBC) Report *(Optional for Enhanced Accuracy)*")

    report_data: Optional[Dict[str, Any]] = None
    report_source_name: Optional[str] = None

    with st.expander("📋 Attach / Review Patient Blood Report (CBC)", expanded=False):
        st.markdown(
            "Adding a Complete Blood Count (CBC) report provides **systemic hematological parameters** "
            "(WBC count, Platelets, Hemoglobin, Blasts, etc.) that cross-validate cell morphology "
            "for higher diagnostic accuracy."
        )

        tab_sample, tab_upload, tab_manual = st.tabs(
            ["⚡ Quick Sample Report", "📁 Upload Report File", "✏️ Enter Values Manually"]
        )

        # Mode A: Sample reports
        with tab_sample:
            sample_report_files = list_sample_reports()
            if sample_report_files:
                sample_options = ["— Do not attach report —"] + [f.name for f in sample_report_files]
                chosen_sample = st.selectbox(
                    "Choose a pre-calibrated clinical sample report (PDF / JSON / CSV):",
                    options=sample_options,
                    index=0,
                )
                if chosen_sample != "— Do not attach report —":
                    sample_path = SAMPLES_REPORTS_DIR / chosen_sample
                    try:
                        ext_lower = sample_path.suffix.lower()
                        if ext_lower == ".pdf":
                            report_data = parse_pdf_blood_report(sample_path)
                        elif ext_lower == ".json":
                            report_data = json.loads(sample_path.read_text(encoding="utf-8"))
                        elif ext_lower == ".csv":
                            report_data = pd.read_csv(sample_path).iloc[0].to_dict()
                        report_source_name = f"Sample: {chosen_sample}"
                        st.success(f"Attached sample report: `{chosen_sample}`")
                    except Exception as err:
                        st.error(f"Failed to read report: {err}")
            else:
                st.caption("No sample reports found in `samples/reports`.")

        # Mode B: Upload PDF, CSV, or JSON
        with tab_upload:
            uploaded_report_file = st.file_uploader(
                "Upload patient CBC report (.pdf, .csv, or .json)",
                type=["pdf", "csv", "json"],
                key="cbc_file_uploader",
                help="PDF lab report, CSV, or JSON file containing clinical CBC fields (WBC, RBC, Hemoglobin, Platelets, Blasts, etc.)",
            )
            if uploaded_report_file is not None:
                parsed = parse_blood_report_file(uploaded_report_file)
                if parsed:
                    report_data = parsed
                    report_source_name = f"Uploaded: {uploaded_report_file.name}"
                    pt_info = f" · Patient: **{parsed.get('patient_name')}**" if parsed.get("patient_name") else ""
                    ext_count = parsed.get("_extracted_count")
                    count_info = f" (Extracted {ext_count} CBC parameters)" if ext_count else ""
                    st.success(f"Loaded blood report from `{uploaded_report_file.name}`{count_info}{pt_info}")

        # Mode C: Manual Parameter Form
        with tab_manual:
            st.caption("Adjust clinical parameters below or test custom patient values:")
            m_col1, m_col2, m_col3 = st.columns(3)

            manual_dict: Dict[str, float] = {}
            with m_col1:
                wbc_val = st.number_input(
                    "WBC Count (10^9/L) [Ref: 4.5 - 11.0]",
                    value=7.2,
                    step=0.5,
                    format="%.2f",
                )
                rbc_val = st.number_input(
                    "RBC Count (10^12/L) [Ref: 4.2 - 5.9]",
                    value=4.80,
                    step=0.1,
                    format="%.2f",
                )
                hgb_val = st.number_input(
                    "Hemoglobin (g/dL) [Ref: 12.0 - 17.5]",
                    value=14.5,
                    step=0.2,
                    format="%.1f",
                )
                plt_val = st.number_input(
                    "Platelet Count (10^9/L) [Ref: 150 - 450]",
                    value=260.0,
                    step=5.0,
                    format="%.1f",
                )

            with m_col2:
                blasts_val = st.number_input(
                    "Peripheral Blasts % [Ref: 0.0%]",
                    value=0.0,
                    step=0.5,
                    format="%.2f",
                )
                neut_val = st.number_input(
                    "Neutrophils % [Ref: 40 - 75%]",
                    value=58.0,
                    step=1.0,
                    format="%.1f",
                )
                lymph_val = st.number_input(
                    "Lymphocytes % [Ref: 20 - 45%]",
                    value=32.0,
                    step=1.0,
                    format="%.1f",
                )
                rdw_val = st.number_input(
                    "RDW % [Ref: 11.5 - 14.5%]",
                    value=12.8,
                    step=0.2,
                    format="%.2f",
                )

            with m_col3:
                mcv_val = st.number_input(
                    "MCV (fL) [Ref: 80 - 100]",
                    value=89.0,
                    step=0.5,
                    format="%.1f",
                )
                mch_val = st.number_input(
                    "MCH (pg) [Ref: 27 - 33]",
                    value=30.0,
                    step=0.5,
                    format="%.1f",
                )
                mchc_val = st.number_input(
                    "MCHC (g/dL) [Ref: 32 - 36]",
                    value=33.5,
                    step=0.5,
                    format="%.1f",
                )

                if st.button("Use Manual Blood Report Values"):
                    report_data = {
                        "wbc": wbc_val,
                        "rbc": rbc_val,
                        "hgb": hgb_val,
                        "plt": plt_val,
                        "blast_cells_pct": blasts_val,
                        "neutrophils_pct": neut_val,
                        "lymphocytes_pct": lymph_val,
                        "rdw": rdw_val,
                        "mcv": mcv_val,
                        "mch": mch_val,
                        "mchc": mchc_val,
                    }
                    report_source_name = "Manual Entry"
                    st.success("Applied manual CBC report values!")

    # ==================== STEP 3: Multi-modal Diagnostics & Inference ====================
    st.divider()

    image_result = None
    report_result = None

    # Run Vision Inference if image provided
    if pil_image is not None and vision_loaded and vision_model is not None and vision_meta is not None:
        arch = vision_meta.get("arch", "resnet18")
        class_names = vision_meta.get("class_names", CLASS_NAMES)
        img_size = int(vision_meta.get("image_size", IMAGE_SIZE))

        with st.spinner("Analyzing cell morphology with ResNet18 & Grad-CAM..."):
            image_result = predict_with_gradcam(
                model=vision_model,
                image=pil_image,
                arch=arch,
                class_names=class_names,
                image_size=img_size,
                device=device,
                gradcam_alpha=gradcam_alpha,
                gradcam_target_idx=gradcam_target_idx,
            )

    # Run Blood Report Inference if report provided
    if report_data is not None and report_loaded and report_bundle is not None:
        with st.spinner("Analyzing CBC blood report parameters with Ensemble AI..."):
            report_result = predict_blood_report(report_data, model_bundle=report_bundle)

    # ---------------- Case A: BOTH Image & Blood Report Available (MULTIMODAL FUSION) ----------------
    if image_result is not None and report_result is not None:
        st.markdown("### 🎯 Multimodal Fused Diagnostic Decision")
        fused = fuse_multimodal_predictions(image_result, report_result)

        # Display fused prediction card
        render_prediction_card(fused, title_prefix="Multimodal Fused Diagnosis")

        # Concordance Banner
        if fused["concordance_level"] == "critical":
            st.error(f"**{fused['concordance']}**: {fused['clinical_insight']}")
        elif fused["concordance_level"] == "normal":
            st.success(f"**{fused['concordance']}**: {fused['clinical_insight']}")
        else:
            st.warning(f"**{fused['concordance']}**: {fused['clinical_insight']}")

        # Modality Breakdown Columns
        st.markdown("#### 🔬 Modality Comparison & Cross-Validation")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown(
                f"""
                <div class="modality-box">
                    <strong>🔬 Microscopic Cell Morphology (ResNet18):</strong><br>
                    Prediction: <strong>{image_result['predicted_display']}</strong><br>
                    Confidence: <strong>{image_result['confidence'] * 100:.2f}%</strong><br>
                    P(Leukemic): <code>{image_result['probabilities']['leukemic'] * 100:.2f}%</code> | 
                    P(Normal): <code>{image_result['probabilities']['normal'] * 100:.2f}%</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_m2:
            st.markdown(
                f"""
                <div class="modality-box">
                    <strong>🩸 Complete Blood Count (Ensemble Model):</strong><br>
                    Prediction: <strong>{report_result['predicted_display']}</strong><br>
                    Confidence: <strong>{report_result['confidence'] * 100:.2f}%</strong><br>
                    P(Leukemic): <code>{report_result['probabilities']['leukemic'] * 100:.2f}%</code> | 
                    P(Normal): <code>{report_result['probabilities']['normal'] * 100:.2f}%</code><br>
                    Lab Alerts: <strong>{report_result['critical_count']} Critical, {report_result['warning_count']} Warnings</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Biomarkers Table
        render_biomarkers_table(report_result["biomarkers"])

        # Grad-CAM Visuals
        st.markdown("#### 🔍 Microscopic Slide & Grad-CAM Morphological Attribution")
        img_size = int(vision_meta.get("image_size", IMAGE_SIZE))
        resized_orig = pil_image.resize((img_size, img_size), Image.Resampling.LANCZOS)
        if show_gradcam:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(resized_orig, caption="Original Blood Smear Cell (224×224)", use_container_width=True)
            with c2:
                st.image(image_result["heatmap_image"], caption="Grad-CAM Activation Map", use_container_width=True)
            with c3:
                st.image(image_result["overlay_image"], caption="Grad-CAM Overlay (Red = Highest Influence)", use_container_width=True)
        else:
            st.image(resized_orig, caption="Original Cell (224×224)", width=280)

    # ---------------- Case B: ONLY Image Available ----------------
    elif image_result is not None:
        st.caption(
            f"Analyzing **{image_source_name}** · Original resolution: "
            f"`{pil_image.width}×{pil_image.height}` → Model input: `{IMAGE_SIZE}×{IMAGE_SIZE}`"
        )
        render_prediction_card(image_result, title_prefix="Cell Smear Vision Diagnosis")

        st.info("💡 **Clinical Tip:** Attach a Complete Blood Count (CBC) report above to cross-validate cell morphology and achieve multimodal accuracy!")

        st.markdown("### Visual Inspection & Grad-CAM Attribution")
        img_size = int(vision_meta.get("image_size", IMAGE_SIZE))
        resized_orig = pil_image.resize((img_size, img_size), Image.Resampling.LANCZOS)
        if show_gradcam:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(resized_orig, caption="Original Cell (224×224)", use_container_width=True)
            with c2:
                st.image(image_result["heatmap_image"], caption="Grad-CAM Activation Map", use_container_width=True)
            with c3:
                st.image(image_result["overlay_image"], caption="Grad-CAM Overlay (Red = Highest Influence)", use_container_width=True)
        else:
            st.image(resized_orig, caption="Original Cell (224×224)", width=280)

    # ---------------- Case C: ONLY Blood Report Available ----------------
    elif report_result is not None:
        st.caption(f"Analyzing blood report from: **{report_source_name}**")
        render_prediction_card(report_result, title_prefix="CBC Blood Report Diagnosis")

        st.info("💡 **Clinical Tip:** Upload a microscopic blood smear cell image above to combine cell morphology with this blood report!")

        render_biomarkers_table(report_result["biomarkers"])

    # ---------------- Case D: Neither Image nor Report Provided ----------------
    else:
        st.info(
            "👉 Please upload or choose a **Microscopic Blood Cell Image**, or attach a **Complete Blood Count (CBC) Report** "
            "(or both for maximum multimodal accuracy) to view the AI diagnosis."
        )

    # Clinical Medical Disclaimer
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Clinical Decision-Support Notice:</strong> This AI screening tool is built for
            research and educational demonstration. It combines deep learning microscopic cell analysis
            (ISBI C-NMC 2019) with clinical Complete Blood Count (CBC) hematological analysis.
            It is not a certified medical diagnostic device and must not replace confirmation by a
            qualified hematopathologist.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
