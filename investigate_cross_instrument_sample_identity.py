"""
Investigate possible cross-instrument sample identity
====================================================

Purpose:
Compare SR-6500 and ASD laboratory TA records using workbook metadata and
spectrum filenames. This script ranks possible relationships; it does NOT
declare any pair to be the same physical specimen.

Inputs:
  data/lithium_spectra/Database/Spectra_list_complete_fixed.xlsx
  Sheet: Lab spectra
  Optional sheet: Original metadata

Outputs:
  outputs/cross_instrument_sample_identity/
    instrument_inventory.csv
    pairwise_identity_candidates.csv
    strongest_identity_candidates.csv
    shared_metadata_values.csv
    possible_explicit_id_matches.csv

Important:
- Exact filename references are not specimen identity proof.
- Matching location/sample type/condition/color is weak evidence.
- Exact coordinates, explicit specimen IDs, or clearly linked observations
  are stronger evidence, but still require source-document confirmation.
"""

from pathlib import Path
import re
from difflib import SequenceMatcher
from itertools import combinations

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"
WORKBOOK = DATABASE / "Spectra_list_complete_fixed.xlsx"
OUTPUT = PROJECT_ROOT / "outputs" / "cross_instrument_sample_identity"

INSTRUMENT_FIELDS = [
    "Acquisition equipment",
    "Instrument",
    "Equipment",
]

METADATA_FIELDS = [
    "Sample type",
    "Sample conditions",
    "Sample face type",
    "Sample color",
    "Location",
]

TEXT_ID_FIELDS = [
    "Sample ID",
    "Specimen ID",
    "Sample identifier",
    "Specimen identifier",
    "Rock ID",
    "Field sample ID",
    "Parent sample",
    "Parent specimen",
    "Observations",
]

MISSING = {"", "nan", "none", "null", "-", "—", "na", "n/a"}


def clean(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in MISSING else re.sub(r"\s+", " ", value)


def normalize_spectrum_name(value):
    name = Path(clean(value)).name.lower()
    if name.endswith(".txt"):
        name = name[:-4]
    name = re.sub(r"\.(asd|sr)$", "", name)
    return name.strip(" ._-")


def classify_instrument(row):
    # Prefer workbook's equipment field.
    for field in INSTRUMENT_FIELDS:
        if field in row.index:
            value = clean(row.get(field, "")).lower()
            if value:
                if "sr-6500" in value or "sr 6500" in value or value == "sr":
                    return "SR-6500"
                if "asd" in value or "fieldspec" in value or "field spec" in value:
                    return "ASD"
                break

    # Filename is a fallback, explicitly marked as inferred.
    name = clean(row.get("Spectrum name", "")).lower()
    if ".sr" in name:
        return "SR-6500 (filename inferred)"
    if ".asd" in name:
        return "ASD (filename inferred)"
    return "Unknown"


def normalize_text(value):
    value = clean(value).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def filename_tokens(value):
    name = normalize_spectrum_name(value)
    # Retain meaningful alphanumeric tokens. Very short tokens are ignored.
    tokens = re.findall(r"[a-z]+|\d+", name)
    return {t for t in tokens if len(t) >= 2}


def token_similarity(a, b):
    ta, tb = filename_tokens(a), filename_tokens(b)
    if not ta or not tb:
        return 0.0, []
    common = sorted(ta & tb)
    union = ta | tb
    return len(common) / len(union), common


def explicit_id_columns(df):
    found = []
    for col in df.columns:
        normalized = re.sub(r"[^a-z]", "", str(col).lower())
        if (
            ("sample" in normalized or "specimen" in normalized or "rock" in normalized)
            and ("id" in normalized or "identifier" in normalized or "code" in normalized)
        ):
            found.append(col)
    return found


def load_workbook():
    if not WORKBOOK.exists():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")

    xls = pd.ExcelFile(WORKBOOK)
    if "Lab spectra" not in xls.sheet_names:
        raise ValueError(
            "Workbook does not contain 'Lab spectra'. "
            f"Available sheets: {xls.sheet_names}"
        )

    lab = pd.read_excel(WORKBOOK, sheet_name="Lab spectra")
    lab["Workbook sheet"] = "Lab spectra"

    # Original metadata can contain the source-level descriptive records.
    if "Original metadata" in xls.sheet_names:
        original = pd.read_excel(WORKBOOK, sheet_name="Original metadata")
        original["Workbook sheet"] = "Original metadata"
        # Keep both sheets in the audit, but use Lab spectra as primary records.
        original.to_csv(OUTPUT / "original_metadata_sheet_export.csv", index=False)

    if "Spectrum name" not in lab.columns:
        raise ValueError("'Lab spectra' sheet has no 'Spectrum name' column")

    lab = lab.copy()
    lab = lab[lab["Spectrum name"].notna()].copy()
    lab["normalized_name"] = lab["Spectrum name"].map(normalize_spectrum_name)
    lab["instrument_class"] = lab.apply(classify_instrument, axis=1)
    lab["metadata_row_number"] = lab.index + 2

    # Retain the first row for duplicate normalized spectrum names and report them.
    duplicate_count = int(lab["normalized_name"].duplicated(keep=False).sum())
    lab = lab.drop_duplicates("normalized_name", keep="first").reset_index(drop=True)

    # Focus this investigation on training-area (TA) sample records.
    if "Spectrum name" in lab.columns:
        ta_mask = lab["Spectrum name"].astype(str).str.strip().str.upper().str.startswith("TA.")
        ta = lab.loc[ta_mask].copy()
    else:
        ta = lab.iloc[0:0].copy()

    return ta, lab, duplicate_count


def get_value(row, field):
    if field not in row.index:
        return ""
    return clean(row.get(field, ""))


def compare_pair(sr, asd, id_cols):
    sr_name = get_value(sr, "Spectrum name")
    asd_name = get_value(asd, "Spectrum name")

    score = 0.0
    evidence = []

    # Filename similarity is a candidate generator, not proof.
    similarity, shared_tokens = token_similarity(sr_name, asd_name)
    if similarity > 0:
        score += 3.0 * similarity
        if shared_tokens:
            evidence.append("shared filename tokens: " + ",".join(shared_tokens))

    name_ratio = SequenceMatcher(
        None, normalize_spectrum_name(sr_name), normalize_spectrum_name(asd_name)
    ).ratio()
    if name_ratio >= 0.45:
        score += 2.0 * name_ratio
        evidence.append(f"filename character similarity={name_ratio:.2f}")

    # Exact explicit IDs are the strongest workbook evidence.
    exact_ids = []
    for field in id_cols:
        a, b = get_value(sr, field), get_value(asd, field)
        if a and b and normalize_text(a) == normalize_text(b):
            exact_ids.append(f"{field}={a}")
    if exact_ids:
        score += 12.0 * len(exact_ids)
        evidence.append("EXACT EXPLICIT ID: " + "; ".join(exact_ids))

    # Exact coordinates are strong but still need specimen-level confirmation.
    x_sr, x_asd = get_value(sr, "X"), get_value(asd, "X")
    y_sr, y_asd = get_value(sr, "Y"), get_value(asd, "Y")
    if x_sr and y_sr and x_asd and y_asd:
        try:
            same_xy = (
                np.isclose(float(x_sr), float(x_asd), atol=1e-8)
                and np.isclose(float(y_sr), float(y_asd), atol=1e-8)
            )
        except ValueError:
            same_xy = normalize_text(x_sr) == normalize_text(x_asd) and normalize_text(y_sr) == normalize_text(y_asd)
        if same_xy:
            score += 10.0
            evidence.append(f"EXACT COORDINATES: X={x_sr}, Y={y_sr}")

    # Observations may mention shared IDs or explicit sample relationships.
    obs_sr = get_value(sr, "Observations")
    obs_asd = get_value(asd, "Observations")
    if obs_sr and obs_asd:
        obs_a, obs_b = normalize_text(obs_sr), normalize_text(obs_asd)
        obs_ratio = SequenceMatcher(None, obs_a, obs_b).ratio()
        if obs_ratio >= 0.65:
            score += 3.0 * obs_ratio
            evidence.append(f"similar observations={obs_ratio:.2f}")

    # Common categories are contextual clues only, deliberately low-weighted.
    for field in METADATA_FIELDS:
        a, b = get_value(sr, field), get_value(asd, field)
        if a and b and normalize_text(a) == normalize_text(b):
            score += 0.25
            evidence.append(f"same {field} (weak context)")

    return {
        "sr_spectrum": sr_name,
        "asd_spectrum": asd_name,
        "identity_candidate_score": round(score, 4),
        "filename_token_similarity": round(similarity, 4),
        "filename_character_similarity": round(name_ratio, 4),
        "shared_filename_tokens": ", ".join(shared_tokens),
        "evidence": " | ".join(evidence) if evidence else "No meaningful shared evidence",
        "sr_location": get_value(sr, "Location"),
        "asd_location": get_value(asd, "Location"),
        "sr_sample_type": get_value(sr, "Sample type"),
        "asd_sample_type": get_value(asd, "Sample type"),
        "sr_conditions": get_value(sr, "Sample conditions"),
        "asd_conditions": get_value(asd, "Sample conditions"),
        "sr_face_type": get_value(sr, "Sample face type"),
        "asd_face_type": get_value(asd, "Sample face type"),
        "sr_color": get_value(sr, "Sample color"),
        "asd_color": get_value(asd, "Sample color"),
        "sr_x": get_value(sr, "X"),
        "sr_y": get_value(sr, "Y"),
        "asd_x": get_value(asd, "X"),
        "asd_y": get_value(asd, "Y"),
        "sr_observations": obs_sr,
        "asd_observations": obs_asd,
        "sr_workbook_row": sr.get("metadata_row_number", ""),
        "asd_workbook_row": asd.get("metadata_row_number", ""),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("CROSS-INSTRUMENT SAMPLE IDENTITY INVESTIGATION")
    print("=" * 76)
    print(f"Workbook: {WORKBOOK}")

    ta, all_lab, duplicate_count = load_workbook()
    print("\nWORKBOOK INVENTORY")
    print("-" * 76)
    print(f"Lab metadata records (unique spectrum names): {len(all_lab)}")
    print(f"TA metadata records: {len(ta)}")
    print(f"Duplicate normalized names removed: {duplicate_count}")

    instrument_counts = ta["instrument_class"].value_counts(dropna=False)
    print("\nTA RECORDS BY INSTRUMENT")
    print("-" * 76)
    print(instrument_counts.to_string())

    inventory = ta[[
        "Spectrum name", "instrument_class", "metadata_row_number"
    ]].copy()
    for field in METADATA_FIELDS + ["X", "Y", "Observations"]:
        if field in ta.columns:
            inventory[field] = ta[field]
    inventory.to_csv(OUTPUT / "instrument_inventory.csv", index=False)

    sr = ta[ta["instrument_class"].str.startswith("SR-6500")].copy()
    asd = ta[ta["instrument_class"].str.startswith("ASD")].copy()

    print("\nPAIRING SEARCH")
    print("-" * 76)
    print(f"SR-6500 records: {len(sr)}")
    print(f"ASD records    : {len(asd)}")
    print(f"Possible cross-instrument pairs examined: {len(sr) * len(asd)}")

    id_cols = explicit_id_columns(ta)
    print(f"Explicit specimen/sample ID columns found: {id_cols if id_cols else 'None'}")

    pair_rows = []
    for _, sr_row in sr.iterrows():
        for _, asd_row in asd.iterrows():
            pair_rows.append(compare_pair(sr_row, asd_row, id_cols))

    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs = pairs.sort_values(
            ["identity_candidate_score", "filename_token_similarity"],
            ascending=False
        )
    pairs.to_csv(OUTPUT / "pairwise_identity_candidates.csv", index=False)

    # Candidate shortlist: include any pair with stronger-than-category-only clues.
    # This threshold is for inspection, not a probability or proof threshold.
    shortlist = pairs[pairs["identity_candidate_score"] >= 2.0].copy()
    shortlist.head(100).to_csv(
        OUTPUT / "strongest_identity_candidates.csv", index=False
    )

    explicit = pairs[
        pairs["evidence"].str.contains("EXACT EXPLICIT ID|EXACT COORDINATES", regex=True)
    ].copy()
    explicit.to_csv(OUTPUT / "possible_explicit_id_matches.csv", index=False)

    print("\nIDENTITY EVIDENCE SUMMARY")
    print("-" * 76)
    print(f"All candidate pairs scored: {len(pairs)}")
    print(f"Pairs shortlisted for manual review (score >= 2): {len(shortlist)}")
    print(f"Pairs with exact explicit ID or coordinate evidence: {len(explicit)}")

    if not pairs.empty:
        print("\nTOP 15 CANDIDATES")
        print("-" * 76)
        cols = [
            "sr_spectrum", "asd_spectrum", "identity_candidate_score",
            "filename_token_similarity", "evidence"
        ]
        print(pairs[cols].head(15).to_string(index=False, max_colwidth=90))

    # Shared metadata values, separately summarized; these are not identity links.
    shared_rows = []
    for field in METADATA_FIELDS:
        if field not in ta.columns:
            continue
        sr_values = {
            normalize_text(v): clean(v)
            for v in sr[field].tolist() if clean(v)
        }
        asd_values = {
            normalize_text(v): clean(v)
            for v in asd[field].tolist() if clean(v)
        }
        common = sorted(set(sr_values) & set(asd_values))
        for key in common:
            shared_rows.append({
                "metadata_field": field,
                "shared_value": sr_values[key],
                "sr_record_count": sum(normalize_text(v) == key for v in sr[field]),
                "asd_record_count": sum(normalize_text(v) == key for v in asd[field]),
                "identity_strength": "WEAK CONTEXT ONLY"
            })

    shared_df = pd.DataFrame(shared_rows)
    shared_df.to_csv(OUTPUT / "shared_metadata_values.csv", index=False)

    print("\nSHARED METADATA VALUES (CONTEXT ONLY)")
    print("-" * 76)
    if shared_df.empty:
        print("No shared category values found.")
    else:
        print(shared_df.to_string(index=False))

    print("\nIMPORTANT INTERPRETATION")
    print("-" * 76)
    print("1. A high candidate score is not a confirmed same-specimen match.")
    print("2. Same location, sample type, condition, face, or color is weak evidence.")
    print("3. Exact coordinates or explicit specimen IDs require source verification.")
    print("4. Do not use fuzzy candidates to calculate instrument calibration offsets.")
    print("5. Confirm candidate pairs using original field notes, labels, or photographs.")

    print("\nOUTPUT FILES")
    print("-" * 76)
    for filename in [
        "instrument_inventory.csv",
        "pairwise_identity_candidates.csv",
        "strongest_identity_candidates.csv",
        "shared_metadata_values.csv",
        "possible_explicit_id_matches.csv",
    ]:
        print(f"- {OUTPUT / filename}")

    print("=" * 76)
    print("INVESTIGATION COMPLETED — NO PAIRS AUTOMATICALLY CONFIRMED")
    print("=" * 76)


if __name__ == "__main__":
    main()
