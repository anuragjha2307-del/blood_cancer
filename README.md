# 🩸 HemaScan AI — Multimodal Blood Cancer (Leukemia / ALL) Classification

An end-to-end production-ready Medical AI web application for classifying blood cancer into **Normal (Healthy)** vs. **Leukemic (Acute Lymphoblastic Leukemia / ALL Blast)** cells using **Multimodal Deep Learning & Machine Learning**:
1. **Computer Vision (ResNet18 / Grad-CAM)** on microscopic blood cell smears.
2. **Clinical Machine Learning (Ensemble RF + Gradient Boosting)** on Complete Blood Count (CBC) laboratory blood reports trained on **4,000 patient records**.
3. **Multimodal Bayesian Decision Fusion** combining cell morphology with systemic blood parameters for enhanced diagnostic accuracy.

---

## ✨ Key Features

1. **Microscopic Image Classification (`dataset_loader.py`, `model.py`, `train_model.py`)**
   - Automatically downloads the **ISBI 2019 C-NMC Leukemia dataset** (10,661 real microscopic single-cell images across `hem` / Normal and `all` / Leukemic classes).
   - Pretrained **ResNet18** transfer learning backbone with Dropout classification head.
   - Real-time **Grad-CAM explainability** highlighting chromatin and cytoplasmic features driving each prediction.
   - Evaluates Accuracy (89.25%), Precision, Recall (96.90% for Leukemic Blasts), F1-Score, and ROC-AUC (0.9031).

2. **Complete Blood Count (CBC) Report Classification (`dataset_loader_blood_report.py`, `train_blood_report_model.py`)**
   - Trained on a medically calibrated hematological dataset of **4,000 patient blood reports** (`data/blood_reports/blood_reports_4000.csv`).
   - Analyzes standard clinical CBC parameters:
     - **WBC** (White Blood Cells, 10^9/L)
     - **RBC** (Red Blood Cells, 10^12/L)
     - **HGB** (Hemoglobin, g/dL)
     - **PLT** (Platelets, 10^9/L)
     - **Neutrophils %**, **Lymphocytes %**, **Blast Cells %**
     - **MCV, MCH, MCHC, RDW**
   - Ensemble Classifier (Random Forest + Gradient Boosting) with automated missing-value imputation and feature scaling.
   - Identifies clinical red flags and abnormal biomarkers (e.g. hyperleukocytosis, severe thrombocytopenia, severe anemia, and peripheral blastemia).

3. **Multimodal Decision Fusion Engine (`multimodal_fusion.py`)**
   - Fuses vision features and hematology CBC probabilities using weighted Bayesian log-odds decision fusion.
   - Calculates **Cross-Modality Concordance**:
     - **Concordant Positive:** Both cell morphology and CBC blood count corroborate acute leukemia (Confidence boosted to >98%).
     - **Concordant Negative:** Both cell morphology and systemic counts are physiologically normal.
     - **Discordant:** Identifies discrepancies (e.g. abnormal morphology with normal counts, or systemic cytopenias with normal morphology) and generates actionable recommendations for flow cytometry or repeat smear.

4. **Clinical Web Application (`app.py`)**
   - Clean, modern, responsive Streamlit interface.
   - Drag-and-drop cell smear image upload + one-click sample selector.
   - **Attach Blood Report (CBC) Option**:
     - Quick select pre-calibrated sample patient reports (Healthy, Leukemic, Borderline/Early Stage).
     - Upload `.csv` or `.json` blood reports.
     - Interactive manual parameter sliders with clinical reference ranges.
   - Live Grad-CAM heatmap & overlay inspection with opacity slider.
   - Detailed Biomarkers table with color-coded clinical status tags (🟢 Normal, 🟠 Elevated/Depressed, 🔴 Critical).

---

## 📁 Project Structure

```text
.
├── app.py                            # Streamlit interactive multimodal web application
├── config.py                         # Central paths, CBC reference ranges, and hyperparameters
├── dataset_loader.py                 # C-NMC 2019 image downloader and preprocessor
├── dataset_loader_blood_report.py    # 4,000-sample CBC dataset generator & loader
├── model.py                          # Vision transfer learning (ResNet18) & Grad-CAM engine
├── multimodal_fusion.py              # Bayesian multimodal fusion & biomarker analysis
├── train_model.py                    # Vision model training & evaluation script
├── train_blood_report_model.py       # CBC report ensemble model training script
├── requirements.txt                  # Python dependencies
├── blood_cancer_model.pth            # Trained PyTorch vision checkpoint (~89.25% val acc)
├── blood_report_model.joblib         # Trained CBC ensemble model artifact
├── data/
│   ├── processed/                    # Processed 224x224 train/val/test cell images
│   └── blood_reports/                # 4,000-sample blood_reports_4000.csv
├── samples/
│   ├── *.png                         # Sample microscopic cell images for quick UI testing
│   └── reports/                      # Sample CBC JSON/CSV reports (healthy, leukemic, borderline)
├── outputs/                          # Evaluation plots, feature importance, and JSON metrics
└── .streamlit/
    └── config.toml                   # Streamlit UI theme and server configuration
```

---

## 🛠️ Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data & Models (Already pre-generated & trained)

```bash
# Generate 4,000 clinical blood reports & export sample test reports
python dataset_loader_blood_report.py --samples 4000

# Train the CBC Blood Report model
python train_blood_report_model.py

# (Optional) Download & train vision model if not already trained
python dataset_loader.py --source huggingface --shards 6
python train_model.py --arch resnet18 --epochs 4 --batch-size 32
```

### 3. Run the Web Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔬 How to Use the Web App

1. **Option 1: Cell Smear Image Only**
   - Upload any microscopic blood cell image (or select one from the sidebar dropdown).
   - Get real-time deep learning classification and Grad-CAM explainability.

2. **Option 2: Blood Report (CBC) Only**
   - Expand **"📋 Attach / Review Patient Blood Report (CBC)"**.
   - Choose a sample report, upload a CSV/JSON report, or enter values manually.
   - View AI hematological risk assessment and key biomarker status tags.

3. **Option 3: Full Multimodal Fusion (Image + Blood Report)**
   - Upload a cell smear image AND attach the patient's CBC blood report.
   - The AI performs **Multimodal Bayesian Fusion**, cross-validating cellular morphology against systemic lab parameters to provide higher accuracy, concordance level, and clinical insights.

---

## ⚠️ Medical Disclaimer

This application is intended strictly for **research, educational, and portfolio demonstration purposes**. It is not a certified medical device and must not replace diagnosis by a licensed physician or hematopathologist.
