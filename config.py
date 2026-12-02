"""
Central configuration for the Blood Cancer (ALL Leukemia) Classification pipeline.
Supports both Microscopic Blood Cell Image Analysis and Blood Report (CBC) Clinical Analysis.
"""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_PATH = BASE_DIR / "blood_cancer_model.pth"
METRICS_PATH = OUTPUT_DIR / "metrics_summary.json"
TRAINING_CURVES_PATH = OUTPUT_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"

# Blood Report (CBC Tabular) paths
BLOOD_REPORT_DATA_DIR = DATA_DIR / "blood_reports"
BLOOD_REPORT_DATA_PATH = BLOOD_REPORT_DATA_DIR / "blood_reports_4000.csv"
BLOOD_REPORT_MODEL_PATH = BASE_DIR / "blood_report_model.joblib"
BLOOD_REPORT_METRICS_PATH = OUTPUT_DIR / "blood_report_metrics.json"
BLOOD_REPORT_IMPORTANCE_PATH = OUTPUT_DIR / "blood_report_feature_importance.png"
SAMPLES_REPORTS_DIR = SAMPLES_DIR / "reports"

# Dataset identifiers
HF_DATASET_REPO = "dwb2023/cnmc-leukemia-2019"
KAGGLE_DATASET_SLUG = "andrewmvd/leukemia-classification"

# Image & preprocessing constants
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Canonical class configuration (binary classification: Normal vs Leukemic)
CLASS_NAMES = ["normal", "leukemic"]
CLASS_DISPLAY_NAMES = {
    "normal": "Normal (Healthy Cell)",
    "leukemic": "Leukemic (ALL Blast Cell)",
}
CLASS_TO_IDX = {"normal": 0, "leukemic": 1}
IDX_TO_CLASS = {0: "normal", 1: "leukemic"}

# Alias mapping across C-NMC 2019, Hugging Face, and Kaggle directory conventions
CLASS_ALIASES = {
    "normal": "normal",
    "healthy": "normal",
    "hem": "normal",
    "benign": "normal",
    "0": "normal",
    "leukemic": "leukemic",
    "leukemia": "leukemic",
    "cancer": "leukemic",
    "cancerous": "leukemic",
    "all": "leukemic",
    "blast": "leukemic",
    "malignant": "leukemic",
    "1": "leukemic",
}

# Complete Blood Count (CBC) Feature Definitions & Clinical Reference Ranges
CBC_FEATURES = [
    "wbc",              # 10^9 / L (Normal: 4.5 - 11.0)
    "rbc",              # 10^12 / L (Normal: 4.2 - 5.9)
    "hgb",              # g/dL (Normal: 12.0 - 17.5)
    "plt",              # 10^9 / L (Normal: 150 - 450)
    "neutrophils_pct",  # % (Normal: 40 - 75)
    "lymphocytes_pct",  # % (Normal: 20 - 45)
    "blast_cells_pct",  # % (Normal: 0.0)
    "mcv",              # fL (Normal: 80 - 100)
    "mch",              # pg (Normal: 27 - 33)
    "mchc",             # g/dL (Normal: 32 - 36)
    "rdw",              # % (Normal: 11.5 - 14.5)
]

CBC_FEATURE_METADATA = {
    "wbc": {
        "name": "White Blood Cell Count (WBC)",
        "unit": "10^9/L",
        "ref_min": 4.5,
        "ref_max": 11.0,
        "step": 0.1,
        "default": 7.2,
        "critical_high": 30.0,
        "critical_low": 2.5,
    },
    "rbc": {
        "name": "Red Blood Cell Count (RBC)",
        "unit": "10^12/L",
        "ref_min": 4.2,
        "ref_max": 5.9,
        "step": 0.1,
        "default": 4.8,
        "critical_low": 3.0,
        "critical_high": 7.0,
    },
    "hgb": {
        "name": "Hemoglobin (HGB)",
        "unit": "g/dL",
        "ref_min": 12.0,
        "ref_max": 17.5,
        "step": 0.1,
        "default": 14.5,
        "critical_low": 9.0,
        "critical_high": 20.0,
    },
    "plt": {
        "name": "Platelet Count (PLT)",
        "unit": "10^9/L",
        "ref_min": 150.0,
        "ref_max": 450.0,
        "step": 1.0,
        "default": 260.0,
        "critical_low": 75.0,
        "critical_high": 600.0,
    },
    "neutrophils_pct": {
        "name": "Neutrophils %",
        "unit": "%",
        "ref_min": 40.0,
        "ref_max": 75.0,
        "step": 0.5,
        "default": 58.0,
        "critical_low": 20.0,
        "critical_high": 85.0,
    },
    "lymphocytes_pct": {
        "name": "Lymphocytes %",
        "unit": "%",
        "ref_min": 20.0,
        "ref_max": 45.0,
        "step": 0.5,
        "default": 30.0,
        "critical_low": 10.0,
        "critical_high": 70.0,
    },
    "blast_cells_pct": {
        "name": "Peripheral Blast Cells %",
        "unit": "%",
        "ref_min": 0.0,
        "ref_max": 0.0,
        "step": 0.1,
        "default": 0.0,
        "critical_high": 1.0,  # Any blast cell in peripheral blood is pathological
    },
    "mcv": {
        "name": "Mean Corpuscular Volume (MCV)",
        "unit": "fL",
        "ref_min": 80.0,
        "ref_max": 100.0,
        "step": 0.5,
        "default": 89.0,
        "critical_low": 70.0,
        "critical_high": 115.0,
    },
    "mch": {
        "name": "Mean Corpuscular Hemoglobin (MCH)",
        "unit": "pg",
        "ref_min": 27.0,
        "ref_max": 33.0,
        "step": 0.5,
        "default": 30.0,
        "critical_low": 22.0,
        "critical_high": 38.0,
    },
    "mchc": {
        "name": "MCHC",
        "unit": "g/dL",
        "ref_min": 32.0,
        "ref_max": 36.0,
        "step": 0.5,
        "default": 33.5,
        "critical_low": 29.0,
        "critical_high": 38.0,
    },
    "rdw": {
        "name": "Red Cell Distribution Width (RDW)",
        "unit": "%",
        "ref_min": 11.5,
        "ref_max": 14.5,
        "step": 0.1,
        "default": 12.8,
        "critical_high": 16.5,
    },
}

# Default split & training hyperparameters
DEFAULT_TRAIN_SPLIT = 0.70
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_TEST_SPLIT = 0.15

DYNAMIC_VAL_RATIO = 0.20  # 80% train / 20% validation split in train_model.py
RANDOM_SEED = 42
DEFAULT_ARCH = "resnet18"
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 10
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-4
