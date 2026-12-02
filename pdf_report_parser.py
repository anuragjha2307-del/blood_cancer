"""
Clinical PDF Blood Report (Complete Blood Count / CBC) Parser.
Extracts hematological parameters (WBC, RBC, Hemoglobin, Platelets, Blasts, etc.)
from digital clinical PDF lab reports using flexible multi-line pattern matching.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pypdf

from config import CBC_FEATURE_METADATA, CBC_FEATURES


# Keyword synonyms for each CBC biomarker
PARAM_KEYWORDS = {
    "wbc": ["white blood cell count", "white blood cell", "white blood cells", "total leukocyte count", "wbc count", "wbc", "tlc", "leukocytes"],
    "rbc": ["red blood cell count", "red blood cell", "red blood cells", "total red cell count", "rbc count", "rbc", "erythrocytes"],
    "hgb": ["hemoglobin", "haemoglobin", "hb/hgb", "hgb", "hb"],
    "plt": ["platelet count", "platelets", "platelet", "plt", "thrombocytes"],
    "blast_cells_pct": ["peripheral blast cells", "peripheral blasts", "blast cells", "blast cell", "blasts", "blast %", "blast"],
    "neutrophils_pct": ["neutrophils", "neutrophil", "neut", "polymorphs", "absolute neutrophil count"],
    "lymphocytes_pct": ["lymphocytes", "lymphocyte", "lymph"],
    "mcv": ["mean corpuscular volume", "mcv"],
    "mch": ["mean corpuscular hemoglobin", "mch"],
    "mchc": ["mean corpuscular hemoglobin concentration", "mchc"],
    "rdw": ["red cell distribution width", "rdw-cv", "rdw_cv", "rdw"],
}


def extract_text_from_pdf(pdf_source: bytes | io.BytesIO | Path | str) -> str:
    """Extract all text content from an uploaded PDF stream or file."""
    if isinstance(pdf_source, (str, Path)):
        reader = pypdf.PdfReader(str(pdf_source))
    elif isinstance(pdf_source, bytes):
        reader = pypdf.PdfReader(io.BytesIO(pdf_source))
    else:
        reader = pypdf.PdfReader(pdf_source)

    text_pages: List[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        text_pages.append(extracted)

    return "\n".join(text_pages)


def parse_cbc_from_text(raw_text: str) -> Dict[str, Any]:
    """
    Parse Complete Blood Count (CBC) parameters and patient demographics from raw report text.
    Handles single-line columns, table formats, and multi-line row wrapping.
    """
    extracted: Dict[str, Any] = {}
    extracted_count = 0
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    # 1. Patient Demographics Extraction
    name_match = re.search(r"(?:patient\s+name|name)\s*[:=\-]?\s*([A-Za-z\s\.\-]+?)(?:\n|,|age|$)", raw_text, re.IGNORECASE)
    if name_match:
        extracted["patient_name"] = name_match.group(1).strip()

    id_match = re.search(r"(?:patient\s+id|uhid|sample\s+id|lab\s+no|reg\s+no)\s*[:=\-]?\s*([A-Za-z0-9\-_]+)", raw_text, re.IGNORECASE)
    if id_match:
        extracted["patient_id"] = id_match.group(1).strip()

    age_match = re.search(r"(?:age|yrs?)\s*[:=\-]?\s*([0-9]{1,3})", raw_text, re.IGNORECASE)
    if age_match:
        try:
            extracted["age"] = int(age_match.group(1))
        except ValueError:
            pass

    gender_match = re.search(r"(?:gender|sex)\s*[:=\-]?\s*(male|female|m|f)\b", raw_text, re.IGNORECASE)
    if gender_match:
        g = gender_match.group(1).upper()
        extracted["gender"] = "M" if g in ("M", "MALE") else "F"

    # 2. Parameter Extraction via line scanning & lookahead
    # Sort keywords by length descending so "White Blood Cell Count" matches before "WBC"
    for param in CBC_FEATURES:
        keywords = sorted(PARAM_KEYWORDS.get(param, [param]), key=len, reverse=True)
        found_num: Optional[float] = None

        for idx, line in enumerate(lines):
            line_lower = line.lower()
            matched_kw = None
            for kw in keywords:
                # Check for exact word or phrase boundary
                pattern = r"(?:\b|^)" + re.escape(kw) + r"(?:\b|\(|$)"
                if re.search(pattern, line_lower):
                    matched_kw = kw
                    break

            if matched_kw:
                # First check if the number is on the SAME line after the keyword
                # e.g. "WBC: 74.5" or "White Blood Cell Count (WBC)  74.5  10^9/L"
                remainder = line_lower.split(matched_kw, 1)[-1]
                num_matches = re.findall(r"([0-9]+\.?[0-9]*)", remainder)
                if num_matches:
                    try:
                        found_num = float(num_matches[0])
                        break
                    except ValueError:
                        pass

                # If not on the same line, check the immediate NEXT line (table row cell)
                if idx + 1 < len(lines):
                    next_line = lines[idx + 1].strip()
                    # Check if next line starts with or is a number
                    next_match = re.search(r"^([0-9]+\.?[0-9]*)", next_line)
                    if next_match:
                        try:
                            found_num = float(next_match.group(1))
                            break
                        except ValueError:
                            pass

        if found_num is not None:
            # Unit adjustment: Platelets in lakhs
            if param == "plt" and 0.05 < found_num < 6.0:
                found_num = found_num * 100.0

            extracted[param] = found_num
            extracted_count += 1
        else:
            default_val = CBC_FEATURE_METADATA.get(param, {}).get("default", 0.0)
            extracted[param] = default_val

    extracted["_extracted_count"] = extracted_count
    extracted["_raw_text_snippet"] = raw_text[:400]
    return extracted


def parse_pdf_blood_report(pdf_source: bytes | io.BytesIO | Path | str) -> Dict[str, Any]:
    """High-level function: reads a PDF report and returns extracted CBC dictionary."""
    text = extract_text_from_pdf(pdf_source)
    if not text.strip():
        raise ValueError("Could not extract any readable text from this PDF file.")
    return parse_cbc_from_text(text)
