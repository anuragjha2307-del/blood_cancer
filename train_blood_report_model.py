"""
Training & Evaluation Pipeline for Complete Blood Count (CBC) Blood Cancer Classifier.
Trains an ensemble Machine Learning model on the 4,000-sample clinical blood report dataset,
saves the model checkpoint (`blood_report_model.joblib`), evaluation metrics,
and feature importance visual analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    BLOOD_REPORT_DATA_PATH,
    BLOOD_REPORT_IMPORTANCE_PATH,
    BLOOD_REPORT_METRICS_PATH,
    BLOOD_REPORT_MODEL_PATH,
    CBC_FEATURE_METADATA,
    CBC_FEATURES,
    DYNAMIC_VAL_RATIO,
    OUTPUT_DIR,
    RANDOM_SEED,
)
from dataset_loader_blood_report import generate_clinical_blood_reports, load_blood_report_dataset


def save_feature_importance_plot(
    feature_names: List[str],
    importances: np.ndarray,
    out_path: Path,
) -> None:
    """Generate high-DPI horizontal bar plot of clinical feature importances."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Format human-friendly labels
    readable_labels = [
        CBC_FEATURE_METADATA.get(f, {}).get("name", f.replace("_", " ").title())
        for f in feature_names
    ]

    indices = np.argsort(importances)
    sorted_features = [readable_labels[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(sorted_features)))
    bars = ax.barh(sorted_features, sorted_importances, color=colors, edgecolor="#1e3a8a", linewidth=0.8)

    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width * 100:.1f}%",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title("Hematological Biomarker Importance in Leukemia Risk Prediction", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Predictive Importance", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(sorted_importances) * 1.18)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def train_blood_report_model(
    data_path: Path = BLOOD_REPORT_DATA_PATH,
    model_path: Path = BLOOD_REPORT_MODEL_PATH,
    output_dir: Path = OUTPUT_DIR,
    val_ratio: float = DYNAMIC_VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict:
    """Train ensemble classifier on blood report dataset with dynamic 80/20 split."""
    if not data_path.exists():
        print(f"[INFO] Blood report dataset not found. Generating 4,000 samples first...")
        generate_clinical_blood_reports(n_samples=4000, seed=seed, output_csv=data_path)

    X, y = load_blood_report_dataset(data_path)
    print(f"[INFO] Loaded {len(X)} clinical blood reports with {X.shape[1]} CBC features.")

    # Dynamic 80% train / 20% validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_ratio,
        stratify=y,
        random_state=seed,
    )

    print(f"[INFO] Split -> Train: {len(X_train)} samples | Val: {len(X_val)} samples (Stratified 80/20)")

    # Base estimators: Random Forest + Gradient Boosting in a soft-voting ensemble
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=4,
        random_state=seed,
        class_weight="balanced",
    )
    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        random_state=seed,
    )

    voting_clf = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft",
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", voting_clf),
        ]
    )

    print("[INFO] Training ensemble hematological classifier...")
    pipeline.fit(X_train, y_train)

    # Validation evaluation
    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    acc = float(accuracy_score(y_val, y_pred))
    prec = float(precision_score(y_val, y_pred, average="macro"))
    rec = float(recall_score(y_val, y_pred, average="macro"))
    f1 = float(f1_score(y_val, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_val, y_prob))
    cm = confusion_matrix(y_val, y_pred).tolist()

    print("\n[INFO] Validation Metrics on 4,000-Sample Blood Report Dataset:")
    print(f"       Accuracy:  {acc * 100:.2f}%")
    print(f"       Precision: {prec * 100:.2f}%")
    print(f"       Recall:    {rec * 100:.2f}%")
    print(f"       F1-Score:  {f1 * 100:.2f}%")
    print(f"       ROC-AUC:   {roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_val, y_pred, target_names=["Normal", "Leukemic"]))

    # Extract feature importances by averaging RF and GB importances
    rf_fitted = voting_clf.named_estimators_["rf"]
    gb_fitted = voting_clf.named_estimators_["gb"]
    importances = (rf_fitted.feature_importances_ + gb_fitted.feature_importances_) / 2.0

    save_feature_importance_plot(CBC_FEATURES, importances, BLOOD_REPORT_IMPORTANCE_PATH)

    metrics_payload = {
        "dataset_samples": len(X),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "features": CBC_FEATURES,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_macro": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
        "feature_importances": {
            feat: round(float(imp), 4) for feat, imp in zip(CBC_FEATURES, importances)
        },
    }

    # Save model artifact bundle
    model_bundle = {
        "pipeline": pipeline,
        "features": CBC_FEATURES,
        "metrics": metrics_payload,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_path)
    print(f"[INFO] Saved trained blood report model checkpoint -> {model_path}")

    BLOOD_REPORT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BLOOD_REPORT_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[INFO] Saved blood report metrics -> {BLOOD_REPORT_METRICS_PATH}")

    return metrics_payload


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Machine Learning model on 4,000-sample Complete Blood Count (CBC) dataset."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=BLOOD_REPORT_DATA_PATH,
        help="Path to blood reports CSV.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BLOOD_REPORT_MODEL_PATH,
        help="Output path for joblib model artifact.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DYNAMIC_VAL_RATIO,
        help="Validation split ratio (default: 0.20 = 80/20).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        train_blood_report_model(
            data_path=args.data_path,
            model_path=args.model_path,
            val_ratio=args.val_ratio,
        )
    except Exception as err:
        print(f"[ERROR] Blood report training failed: {err}", file=sys.stderr)
        sys.exit(1)

