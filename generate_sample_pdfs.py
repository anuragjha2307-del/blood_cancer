"""
Generate realistic sample clinical Complete Blood Count (CBC) PDF laboratory reports
using reportlab, so users can test PDF upload immediately.
"""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from config import SAMPLES_REPORTS_DIR


def create_sample_pdf(output_path: Path, patient_id: str, patient_name: str, age: int, gender: str, cbc_data: dict, diagnosis_note: str):
    doc = SimpleDocTemplate(str(output_path), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    # Title & Header
    header_style = ParagraphStyle(
        "HeaderTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    story.append(Paragraph("🏥 METROPOLITAN HEMATOLOGY & ONCOLOGY LABS", header_style))
    story.append(Paragraph("<b>DEPARTMENT OF CLINICAL PATHOLOGY — COMPLETE BLOOD COUNT (CBC)</b>", styles["Normal"]))
    story.append(Spacer(1, 14))

    # Patient info table
    info_data = [
        [f"Patient ID: {patient_id}", f"Name: {patient_name}", f"Age / Gender: {age} Y / {gender}"],
        ["Referred By: Dr. S. K. Mehta, MD (Hemato-Oncology)", "Sample Type: EDTA Whole Blood", "Specimen Status: Verified"],
    ]
    info_table = Table(info_data, colWidths=[200, 180, 160])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f1f5f9')),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#1e293b')),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 14))

    # CBC Test Results Table
    results_data = [
        ["TEST NAME", "RESULT", "UNITS", "REFERENCE RANGE"],
        ["White Blood Cell Count (WBC)", str(cbc_data.get("wbc", "")), "10^9/L", "4.5 - 11.0"],
        ["Red Blood Cell Count (RBC)", str(cbc_data.get("rbc", "")), "10^12/L", "4.2 - 5.9"],
        ["Hemoglobin (Hb/HGB)", str(cbc_data.get("hgb", "")), "g/dL", "12.0 - 17.5"],
        ["Platelet Count (PLT)", str(cbc_data.get("plt", "")), "10^9/L", "150 - 450"],
        ["Peripheral Blast Cells", str(cbc_data.get("blast_cells_pct", "")), "%", "0.0"],
        ["Neutrophils", str(cbc_data.get("neutrophils_pct", "")), "%", "40.0 - 75.0"],
        ["Lymphocytes", str(cbc_data.get("lymphocytes_pct", "")), "%", "20.0 - 45.0"],
        ["Mean Corpuscular Volume (MCV)", str(cbc_data.get("mcv", "")), "fL", "80.0 - 100.0"],
        ["Mean Corpuscular Hemoglobin (MCH)", str(cbc_data.get("mch", "")), "pg", "27.0 - 33.0"],
        ["MCHC", str(cbc_data.get("mchc", "")), "g/dL", "32.0 - 36.0"],
        ["Red Cell Distribution Width (RDW)", str(cbc_data.get("rdw", "")), "%", "11.5 - 14.5"],
    ]

    res_table = Table(results_data, colWidths=[210, 110, 100, 120])
    res_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 9.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
    ]))
    story.append(res_table)
    story.append(Spacer(1, 14))

    # Notes
    story.append(Paragraph(f"<b>Pathologist Remarks:</b> {diagnosis_note}", styles["Normal"]))
    doc.build(story)
    print(f"[INFO] Generated sample PDF report -> {output_path}")


if __name__ == "__main__":
    SAMPLES_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Leukemic sample PDF
    create_sample_pdf(
        output_path=SAMPLES_REPORTS_DIR / "sample_leukemic_report.pdf",
        patient_id="UHID-90821-LEUK",
        patient_name="Rahul Verma",
        age=29,
        gender="M",
        cbc_data={
            "wbc": 74.5,
            "rbc": 2.45,
            "hgb": 7.9,
            "plt": 38.0,
            "blast_cells_pct": 21.5,
            "neutrophils_pct": 14.0,
            "lymphocytes_pct": 62.0,
            "mcv": 93.2,
            "mch": 31.0,
            "mchc": 32.8,
            "rdw": 17.6,
        },
        diagnosis_note="Peripheral blood smear demonstrates prominent immature blast proliferation (21.5%) accompanied by severe normocytic normochromic anemia and marked thrombocytopenia. Features are highly suggestive of Acute Lymphoblastic Leukemia (ALL). Urgent bone marrow biopsy and immunophenotyping recommended."
    )

    # 2. Healthy sample PDF
    create_sample_pdf(
        output_path=SAMPLES_REPORTS_DIR / "sample_healthy_report.pdf",
        patient_id="UHID-44210-NORM",
        patient_name="Pooja Sharma",
        age=32,
        gender="F",
        cbc_data={
            "wbc": 6.8,
            "rbc": 4.65,
            "hgb": 13.8,
            "plt": 275.0,
            "blast_cells_pct": 0.0,
            "neutrophils_pct": 59.0,
            "lymphocytes_pct": 32.5,
            "mcv": 88.5,
            "mch": 29.8,
            "mchc": 33.6,
            "rdw": 12.4,
        },
        diagnosis_note="Complete Blood Count is within normal physiological limits. No atypical lymphocytes or circulating blast cells identified."
    )

    # 3. Borderline / Early suspicion sample PDF
    create_sample_pdf(
        output_path=SAMPLES_REPORTS_DIR / "sample_borderline_report.pdf",
        patient_id="UHID-71044-BORD",
        patient_name="Anil Kumar",
        age=45,
        gender="M",
        cbc_data={
            "wbc": 14.8,
            "rbc": 3.65,
            "hgb": 10.4,
            "plt": 92.0,
            "blast_cells_pct": 3.2,
            "neutrophils_pct": 34.0,
            "lymphocytes_pct": 52.0,
            "mcv": 90.0,
            "mch": 29.5,
            "mchc": 33.0,
            "rdw": 15.2,
        },
        diagnosis_note="Mild leukocytosis with low-level peripheral blasts (3.2%), moderate thrombocytopenia, and mild-to-moderate anemia. Clinical correlation and hematopathology consultation advised."
    )

