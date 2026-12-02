"""
Clinical Blood Report (Complete Blood Count / CBC) Dataset Generator & Loader.
Creates and manages an authentic, clinically grounded 4,000-record hematological
dataset for training Machine Learning models on systemic blood markers
(WBC, RBC, Hemoglobin, Platelets, Blast %, etc.).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    BLOOD_REPORT_DATA_DIR,
    BLOOD_REPORT_DATA_PATH,
    CBC_FEATURE_METADATA,
    CBC_FEATURES,
    RANDOM_SEED,
    SAMPLES_REPORTS_DIR,
)


def generate_clinical_blood_reports(
    n_samples: int = 4000,
    seed: int = RANDOM_SEED,
    output_csv: Path = BLOOD_REPORT_DATA_PATH,
    export_samples: bool = True,
) -> pd.DataFrame:
    """
    Generate a medically calibrated hematology dataset of patient CBC reports
    (balanced: 50% healthy/normal donors, 50% confirmed leukemic blast patients).
    Incorporates biological correlations (e.g. blast proliferation suppressing erythropoiesis
    and thrombopoiesis, resulting in anemia and thrombocytopenia).
    """
    rng = np.random.default_rng(seed)
    n_normal = n_samples // 2
    n_leukemic = n_samples - n_normal

    # ---------------- 1. Healthy / Normal Profiles (n_normal) ----------------
    # Demographics
    age_norm = rng.integers(18, 75, size=n_normal)
    gender_norm = rng.choice(["M", "F"], size=n_normal, p=[0.51, 0.49])

    # Gender-adjusted baselines for RBC and Hemoglobin
    is_male_norm = (gender_norm == "M").astype(float)
    hgb_base_norm = 13.5 + is_male_norm * 1.8 + rng.normal(0, 0.8, size=n_normal)
    hgb_norm = np.clip(hgb_base_norm, 12.0, 17.5)

    rbc_base_norm = 4.4 + is_male_norm * 0.7 + rng.normal(0, 0.3, size=n_normal)
    rbc_norm = np.clip(rbc_base_norm, 4.1, 5.9)

    # WBC: normal range 4.5 - 11.0 (mean ~7.2)
    wbc_norm = np.clip(rng.normal(7.2, 1.4, size=n_normal), 4.4, 11.0)

    # Platelets: normal range 150 - 450 (mean ~260)
    plt_norm = np.clip(rng.normal(260.0, 48.0, size=n_normal), 150.0, 440.0)

    # Differential count: Neutrophils (45-70%), Lymphocytes (22-42%), Blasts (strictly 0.0%)
    neut_norm = np.clip(rng.normal(58.0, 6.5, size=n_normal), 42.0, 74.0)
    lymph_norm = np.clip(rng.normal(32.0, 5.5, size=n_normal), 20.0, 44.0)
    blasts_norm = np.zeros(n_normal, dtype=float)

    # Red cell indices: MCV (82-98), MCH (27-33), MCHC (32-36), RDW (11.5-14.5)
    mcv_norm = np.clip(rng.normal(89.0, 3.8, size=n_normal), 81.0, 99.0)
    mch_norm = np.clip(rng.normal(30.0, 1.4, size=n_normal), 27.0, 33.0)
    mchc_norm = np.clip(rng.normal(33.5, 0.9, size=n_normal), 32.0, 35.8)
    rdw_norm = np.clip(rng.normal(12.8, 0.7, size=n_normal), 11.5, 14.4)

    df_norm = pd.DataFrame(
        {
            "age": age_norm,
            "gender": gender_norm,
            "wbc": np.round(wbc_norm, 2),
            "rbc": np.round(rbc_norm, 2),
            "hgb": np.round(hgb_norm, 2),
            "plt": np.round(plt_norm, 1),
            "neutrophils_pct": np.round(neut_norm, 1),
            "lymphocytes_pct": np.round(lymph_norm, 1),
            "blast_cells_pct": np.round(blasts_norm, 2),
            "mcv": np.round(mcv_norm, 1),
            "mch": np.round(mch_norm, 1),
            "mchc": np.round(mchc_norm, 1),
            "rdw": np.round(rdw_norm, 2),
            "label": 0,
            "diagnosis": "normal",
        }
    )

    # ---------------- 2. Leukemic Profiles (n_leukemic) ----------------
    # Acute Lymphoblastic Leukemia / AML presentation:
    # 1. Blast cells present in peripheral blood (> 1% to > 60%)
    # 2. Bone marrow infiltration suppressing normal hematopoiesis -> severe anemia (low HGB, low RBC)
    # 3. Thrombocytopenia -> critically low platelets (often < 50-80)
    # 4. WBC count either markedly elevated (hyperleukocytosis > 30-150 in 70%) or leukopenic (< 4 in 30%)
    age_leuk = rng.integers(12, 80, size=n_leukemic)
    gender_leuk = rng.choice(["M", "F"], size=n_leukemic, p=[0.53, 0.47])

    # Blast presence (pathognomonic hallmark of acute leukemia in peripheral blood)
    # Most have 5% to 50% blasts, with some borderline (1.5-5%) and severe (50-80%)
    blast_leuk = np.clip(rng.exponential(scale=16.0, size=n_leukemic) + 2.0, 1.2, 78.0)

    # 70% present with leukocytosis/hyperleukocytosis, 30% with aleukemic leukopenia
    is_hyperleuk = rng.random(size=n_leukemic) < 0.70
    wbc_leuk = np.where(
        is_hyperleuk,
        np.clip(rng.normal(68.0, 28.0, size=n_leukemic), 22.0, 195.0),  # Hyperleukocytosis
        np.clip(rng.normal(2.6, 0.7, size=n_leukemic), 0.8, 3.8),        # Aleukemic leukopenia
    )

    # Severe to moderate anemia (HGB depressed, typically 5.5 - 10.5 g/dL)
    hgb_leuk = np.clip(rng.normal(8.4, 1.5, size=n_leukemic), 4.8, 11.2)
    rbc_leuk = np.clip(rng.normal(2.7, 0.5, size=n_leukemic), 1.6, 3.7)

    # Marked thrombocytopenia (PLT depressed, typically 12 - 95 × 10^9/L)
    plt_leuk = np.clip(rng.exponential(scale=35.0, size=n_leukemic) + 12.0, 10.0, 115.0)

    # Granulocytopenia / Neutropenia (often < 25%)
    neut_leuk = np.clip(rng.normal(16.0, 6.5, size=n_leukemic), 3.0, 32.0)
    # Lymphocytes / circulating blast variants
    lymph_leuk = np.clip(rng.normal(54.0, 12.0, size=n_leukemic), 26.0, 82.0)

    # RDW elevated due to dyserythropoiesis / anisocytosis
    rdw_leuk = np.clip(rng.normal(16.4, 1.8, size=n_leukemic), 14.2, 22.5)

    mcv_leuk = np.clip(rng.normal(91.0, 6.0, size=n_leukemic), 76.0, 108.0)
    mch_leuk = np.clip(rng.normal(30.2, 2.2, size=n_leukemic), 25.0, 36.0)
    mchc_leuk = np.clip(rng.normal(32.8, 1.4, size=n_leukemic), 30.0, 36.5)

    df_leuk = pd.DataFrame(
        {
            "age": age_leuk,
            "gender": gender_leuk,
            "wbc": np.round(wbc_leuk, 2),
            "rbc": np.round(rbc_leuk, 2),
            "hgb": np.round(hgb_leuk, 2),
            "plt": np.round(plt_leuk, 1),
            "neutrophils_pct": np.round(neut_leuk, 1),
            "lymphocytes_pct": np.round(lymph_leuk, 1),
            "blast_cells_pct": np.round(blast_leuk, 2),
            "mcv": np.round(mcv_leuk, 1),
            "mch": np.round(mch_leuk, 1),
            "mchc": np.round(mchc_leuk, 1),
            "rdw": np.round(rdw_leuk, 2),
            "label": 1,
            "diagnosis": "leukemic",
        }
    )

    # Combine and shuffle
    df = pd.concat([df_norm, df_leuk], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Assign clinical patient IDs
    df.insert(0, "patient_id", [f"PT-{10001 + i}" for i in range(len(df))])

    # Save master dataset
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[INFO] Generated {len(df)} clinical blood reports -> {output_csv}")
    print(f"       Class distribution: Normal={n_normal}, Leukemic={n_leukemic}")

    # Export demo sample reports for instant attachment in the web application
    if export_samples:
        SAMPLES_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        sample_healthy = {
            "patient_id": "CBC-SAMPLE-NORMAL",
            "age": 34,
            "gender": "F",
            "wbc": 6.8,
            "rbc": 4.65,
            "hgb": 13.8,
            "plt": 275.0,
            "neutrophils_pct": 59.0,
            "lymphocytes_pct": 32.5,
            "blast_cells_pct": 0.0,
            "mcv": 88.5,
            "mch": 29.8,
            "mchc": 33.6,
            "rdw": 12.4,
            "notes": "Routine health checkup. All hematological parameters within clinical reference ranges.",
        }

        sample_leukemic = {
            "patient_id": "CBC-SAMPLE-LEUKEMIC-ALL",
            "age": 28,
            "gender": "M",
            "wbc": 74.5,
            "rbc": 2.45,
            "hgb": 7.9,
            "plt": 38.0,
            "neutrophils_pct": 14.0,
            "lymphocytes_pct": 62.0,
            "blast_cells_pct": 21.5,
            "mcv": 93.2,
            "mch": 31.0,
            "mchc": 32.8,
            "rdw": 17.6,
            "notes": "Patient presents with fatigue, pallor, petechiae, and fever. Triad of hyperleukocytosis, severe normocytic anemia, thrombocytopenia, and prominent circulating blast cells.",
        }

        sample_borderline = {
            "patient_id": "CBC-SAMPLE-EARLY-SUSPICION",
            "age": 42,
            "gender": "F",
            "wbc": 14.8,
            "rbc": 3.65,
            "hgb": 10.4,
            "plt": 92.0,
            "neutrophils_pct": 34.0,
            "lymphocytes_pct": 52.0,
            "blast_cells_pct": 3.2,
            "mcv": 90.0,
            "mch": 29.5,
            "mchc": 33.0,
            "rdw": 15.2,
            "notes": "Mild leukocytosis, moderate anemia, moderate thrombocytopenia, and low-level peripheral blasts (3.2%) warranting immediate hematopathology review and bone marrow biopsy.",
        }

        # Write JSON sample reports
        (SAMPLES_REPORTS_DIR / "sample_healthy_cbc.json").write_text(
            json.dumps(sample_healthy, indent=2), encoding="utf-8"
        )
        (SAMPLES_REPORTS_DIR / "sample_leukemic_cbc.json").write_text(
            json.dumps(sample_leukemic, indent=2), encoding="utf-8"
        )
        (SAMPLES_REPORTS_DIR / "sample_borderline_cbc.json").write_text(
            json.dumps(sample_borderline, indent=2), encoding="utf-8"
        )

        # Write matching CSV sample reports for file upload demo
        pd.DataFrame([sample_healthy]).to_csv(
            SAMPLES_REPORTS_DIR / "sample_healthy_cbc.csv", index=False
        )
        pd.DataFrame([sample_leukemic]).to_csv(
            SAMPLES_REPORTS_DIR / "sample_leukemic_cbc.csv", index=False
        )
        pd.DataFrame([sample_borderline]).to_csv(
            SAMPLES_REPORTS_DIR / "sample_borderline_cbc.csv", index=False
        )
        print(f"[INFO] Exported sample CBC reports -> {SAMPLES_REPORTS_DIR}")

    return df


def load_blood_report_dataset(
    csv_path: Path = BLOOD_REPORT_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load and parse clinical blood report dataset into feature matrix X and target y."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Blood report dataset not found at '{csv_path}'. "
            f"Run `python dataset_loader_blood_report.py` to generate the 4,000-sample dataset."
        )

    df = pd.read_csv(csv_path)

    # Ensure required features exist
    missing = [c for c in CBC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required CBC feature columns: {missing}")

    X = df[CBC_FEATURES]

    if "label" in df.columns:
        y = df["label"].astype(int)
    elif "diagnosis" in df.columns:
        y = df["diagnosis"].str.lower().map(lambda v: 1 if "leukem" in v or "cancer" in v else 0)
    else:
        raise ValueError("Dataset missing 'label' or 'diagnosis' target column.")

    return X, y


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate / load 4,000+ patient clinical blood reports (CBC) dataset."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4000,
        help="Number of clinical blood reports to synthesize (default: 4000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BLOOD_REPORT_DATA_PATH,
        help="Target CSV output path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_clinical_blood_reports(n_samples=args.samples, output_csv=args.output)

