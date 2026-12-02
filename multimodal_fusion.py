"""
Multimodal Fusion Engine for Blood Cancer Diagnosis.
Combines Deep Learning microscopic blood cell image predictions (ResNet18 / Grad-CAM)
with Complete Blood Count (CBC) blood report analysis (Ensemble Classifier)
to provide high-accuracy, cross-validated clinical decision support.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config import (
    BLOOD_REPORT_MODEL_PATH,
    CBC_FEATURE_METADATA,
    CBC_FEATURES,
    CLASS_DISPLAY_NAMES,
)


def load_blood_report_model(model_path: Path = BLOOD_REPORT_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load the trained blood report machine learning model artifact bundle."""
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception as exc:
        print(f"[WARN] Failed to load blood report model from {model_path}: {exc}")
        return None


def evaluate_blood_report_biomarkers(report_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Compare patient CBC blood report parameters against standard clinical reference ranges.
    Returns status (NORMAL, LOW, HIGH, CRITICAL_LOW, CRITICAL_HIGH) and severity for each marker.
    """
    evaluations: List[Dict[str, Any]] = []

    for feat in CBC_FEATURES:
        meta = CBC_FEATURE_METADATA.get(feat, {})
        val = report_dict.get(feat)
        if val is None:
            continue

        try:
            val_float = float(val)
        except (ValueError, TypeError):
            continue

        ref_min = meta.get("ref_min", 0.0)
        ref_max = meta.get("ref_max", 100.0)
        crit_low = meta.get("critical_low")
        crit_high = meta.get("critical_high")

        status = "NORMAL"
        badge_color = "normal"  # normal, warning, critical

        if crit_high is not None and val_float >= crit_high:
            status = "CRITICAL HIGH"
            badge_color = "critical"
        elif crit_low is not None and val_float <= crit_low:
            status = "CRITICAL LOW"
            badge_color = "critical"
        elif val_float > ref_max:
            status = "HIGH"
            badge_color = "warning"
        elif val_float < ref_min:
            status = "LOW"
            badge_color = "warning"

        evaluations.append(
            {
                "feature": feat,
                "name": meta.get("name", feat),
                "value": val_float,
                "unit": meta.get("unit", ""),
                "ref_range": f"{ref_min} - {ref_max} {meta.get('unit', '')}".strip(),
                "status": status,
                "badge_color": badge_color,
            }
        )

    return evaluations


def predict_blood_report(
    report_dict: Dict[str, Any],
    model_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run Machine Learning inference on Complete Blood Count (CBC) parameters.
    Returns predicted class, probabilities, risk level, and biomarker evaluations.
    """
    if model_bundle is None:
        model_bundle = load_blood_report_model()

    if model_bundle is None:
        raise RuntimeError(
            "Blood report model not found. Run `python train_blood_report_model.py` first."
        )

    pipeline = model_bundle["pipeline"]
    features = model_bundle.get("features", CBC_FEATURES)

    # Build single-row DataFrame with defaults for any missing features
    row_data = {}
    for feat in features:
        val = report_dict.get(feat)
        if val is None or str(val).strip() == "":
            val = CBC_FEATURE_METADATA.get(feat, {}).get("default", 0.0)
        try:
            row_data[feat] = [float(val)]
        except (ValueError, TypeError):
            row_data[feat] = [CBC_FEATURE_METADATA.get(feat, {}).get("default", 0.0)]

    input_df = pd.DataFrame(row_data)

    probs = pipeline.predict_proba(input_df)[0]
    p_normal = float(probs[0])
    p_leukemic = float(probs[1])

    pred_idx = int(np.argmax(probs))
    pred_class = "leukemic" if pred_idx == 1 else "normal"
    confidence = float(probs[pred_idx])

    biomarkers = evaluate_blood_report_biomarkers(report_dict)

    # Count clinical red flags
    critical_flags = [b for b in biomarkers if b["badge_color"] == "critical"]
    warning_flags = [b for b in biomarkers if b["badge_color"] == "warning"]

    return {
        "predicted_idx": pred_idx,
        "predicted_class": pred_class,
        "predicted_display": CLASS_DISPLAY_NAMES.get(pred_class, pred_class.title()),
        "confidence": confidence,
        "probabilities": {
            "normal": p_normal,
            "leukemic": p_leukemic,
        },
        "biomarkers": biomarkers,
        "critical_count": len(critical_flags),
        "warning_count": len(warning_flags),
        "raw_features": {feat: row_data[feat][0] for feat in features},
    }


def fuse_multimodal_predictions(
    image_result: Optional[Dict[str, Any]],
    report_result: Optional[Dict[str, Any]],
    alpha_image: float = 0.50,
    beta_report: float = 0.50,
) -> Dict[str, Any]:
    """
    Perform Decision-Level Bayesian Fusion between microscopic cell image predictions
    and systemic CBC blood report predictions.
    """
    if image_result is None and report_result is None:
        raise ValueError("At least one modality (image or blood report) must be provided.")

    # Single modality fallbacks
    if image_result is not None and report_result is None:
        return {
            "mode": "image_only",
            "predicted_class": image_result["predicted_class"],
            "predicted_display": image_result["predicted_display"],
            "confidence": image_result["confidence"],
            "probabilities": image_result["probabilities"],
            "concordance": "N/A (Single Modality)",
            "concordance_level": "info",
            "clinical_insight": "Analysis based solely on microscopic single-cell morphology.",
            "image_result": image_result,
            "report_result": None,
        }

    if image_result is None and report_result is not None:
        return {
            "mode": "report_only",
            "predicted_class": report_result["predicted_class"],
            "predicted_display": report_result["predicted_display"],
            "confidence": report_result["confidence"],
            "probabilities": report_result["probabilities"],
            "concordance": "N/A (Single Modality)",
            "concordance_level": "info",
            "clinical_insight": "Analysis based solely on Complete Blood Count (CBC) laboratory values.",
            "image_result": None,
            "report_result": report_result,
        }

    # Both modalities present: Full Multimodal Fusion
    p_img_leuk = float(image_result["probabilities"].get("leukemic", 0.5))
    p_rep_leuk = float(report_result["probabilities"].get("leukemic", 0.5))

    # Avoid boundary zeros/ones for stable logarithmic/Bayesian combination
    eps = 1e-5
    p1 = np.clip(p_img_leuk, eps, 1.0 - eps)
    p2 = np.clip(p_rep_leuk, eps, 1.0 - eps)

    # Log-odds weighted fusion
    log_odds = alpha_image * np.log(p1 / (1.0 - p1)) + beta_report * np.log(p2 / (1.0 - p2))
    fused_p_leuk = float(1.0 / (1.0 + np.exp(-log_odds)))
    fused_p_norm = float(1.0 - fused_p_leuk)

    fused_class = "leukemic" if fused_p_leuk >= 0.50 else "normal"
    fused_conf = max(fused_p_leuk, fused_p_norm)

    # Clinical Concordance Assessment
    img_class = image_result["predicted_class"]
    rep_class = report_result["predicted_class"]

    if img_class == rep_class:
        if fused_class == "leukemic":
            concordance = "High Concordance — Positive Malignancy"
            concordance_level = "critical"
            insight = (
                "Both microscopic cell morphology (blast characteristics) and systemic blood report "
                "(cytopenias / blast proliferation) strongly corroborate acute leukemia."
            )
        else:
            concordance = "High Concordance — Healthy / Benign"
            concordance_level = "normal"
            insight = (
                "Both microscopic cell morphology and systemic hematology parameters are within "
                "normal physiological reference ranges."
            )
    else:
        concordance = "Discordant Modalities — Clinical Review Required"
        concordance_level = "warning"
        insight = (
            f"Discrepancy detected: Microscopic morphology suggests '{img_class.title()}' while "
            f"the CBC blood report indicates '{rep_class.title()}'. Multimodal fused confidence is "
            f"weighted. Recommendation: Perform flow cytometry immunophenotyping or repeat blood smear."
        )

    return {
        "mode": "multimodal_fusion",
        "predicted_class": fused_class,
        "predicted_display": CLASS_DISPLAY_NAMES.get(fused_class, fused_class.title()),
        "confidence": fused_conf,
        "probabilities": {
            "normal": fused_p_norm,
            "leukemic": fused_p_leuk,
        },
        "concordance": concordance,
        "concordance_level": concordance_level,
        "clinical_insight": insight,
        "image_result": image_result,
        "report_result": report_result,
    }

