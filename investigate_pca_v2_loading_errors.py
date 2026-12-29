"""
investigate_pca_v2_loading_errors.py

Forensic audit of the raw lab spectra that PCA v2 was expected to load.
This script does NOT modify source spectra or the PCA v2 script.

It independently checks:
- raw file inventory by category and instrument
- metadata filename matching
- spectral header detection and numeric-row parsing
- band count and wavelength grid
- non-finite / negative values
- likely reflectance scale issues
- likely reasons a file may have been rejected

Run from the project root:
    python investigate_pca_v2_loading_errors.py
"""

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_ROOT = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"
RAW_ROOT = DATABASE_ROOT / "Lab spectra" / "Raw spectra"
WORKBOOK = DATABASE_ROOT / "Spectra_list_complete_fixed.xlsx"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "pca_v2_loading_error_investigation"

EXPECTED_BANDS = 2151
EXPECTED_WL_MIN = 350.0
EXPECTED_WL_MAX = 2500.0
CATEGORIES = ["L", "TA", "SC"]


def clean_name(value):
    """Normalize workbook/file names for exact matching."""
    if pd.isna(value):
        return ""
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    name = re.sub(r"\.txt$", "", name, flags=re.I)
    name = re.sub(r"\.(asd|sr)$", "", name, flags=re.I)
    return re.sub(r"\s+", "", name).lower()


def detect_instrument(path, header_lines):
    text = " ".join(header_lines[:60]).lower()
    name = path.name.lower()
    if "sr-6500" in text or "reflect. %" in text or "reflect %" in text:
        return "SR-6500"
    if "fieldspec" in text or " ASD" in f" {text}" or name.endswith(".asd.txt"):
        return "ASD"
    if name.endswith(".sr.txt"):
        return "SR-6500 (filename inferred)"
    return "Unknown"


def find_data_header(lines):
    for i, line in enumerate(lines):
        low = line.strip().lower()
        if re.search(r"\bwvl\b", low) or "wavelength" in low:
            return i
    return None


def parse_numeric_spectrum(path):
    result = {
        "header_found": False,
        "numeric_rows": 0,
        "column_count_ok": False,
        "band_count": 0,
        "wavelength_min": np.nan,
        "wavelength_max": np.nan,
        "wavelength_increasing": False,
        "wavelength_step_median": np.nan,
        "reflectance_min": np.nan,
        "reflectance_max": np.nan,
        "reflectance_mean": np.nan,
        "nonfinite_count": 0,
        "negative_count": 0,
        "above_one_count": 0,
        "parse_error": "",
        "instrument": "Unknown",
        "unit_hint": "Unknown",
    }

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:
        result["parse_error"] = f"file_read_error: {exc}"
        return result

    result["instrument"] = detect_instrument(path, lines)
    header_idx = find_data_header(lines)
    if header_idx is None:
        result["parse_error"] = "no_Wvl_or_Wavelength_header"
        return result

    result["header_found"] = True
    header = lines[header_idx].strip().lower()
    if "reflect. %" in header or "reflect %" in header:
        result["unit_hint"] = "percent"
    elif "reflectance" in header:
        result["unit_hint"] = "fraction_or_unspecified"

    wavelengths, values = [], []
    bad_numeric_rows = 0

    for line in lines[header_idx + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = re.split(r"[\s,;]+", stripped)
        if len(parts) < 2:
            continue
        try:
            wl = float(parts[0])
            val = float(parts[1])
            wavelengths.append(wl)
            values.append(val)
        except ValueError:
            # Ignore trailing non-data text, but count lines that look numeric.
            if re.match(r"^[+-]?\d", stripped):
                bad_numeric_rows += 1

    result["numeric_rows"] = len(values)
    if len(values) == 0:
        result["parse_error"] = "no_numeric_spectral_rows_after_header"
        return result

    wl = np.asarray(wavelengths, dtype=float)
    refl = np.asarray(values, dtype=float)
    result["band_count"] = len(refl)
    result["column_count_ok"] = True
    result["wavelength_min"] = float(np.nanmin(wl))
    result["wavelength_max"] = float(np.nanmax(wl))
    result["wavelength_increasing"] = bool(np.all(np.diff(wl) > 0))
    if len(wl) > 1:
        result["wavelength_step_median"] = float(np.nanmedian(np.diff(wl)))

    result["nonfinite_count"] = int((~np.isfinite(refl)).sum())
    finite = refl[np.isfinite(refl)]
    if len(finite):
        result["reflectance_min"] = float(np.min(finite))
        result["reflectance_max"] = float(np.max(finite))
        result["reflectance_mean"] = float(np.mean(finite))
        result["negative_count"] = int((finite < 0).sum())
        result["above_one_count"] = int((finite > 1).sum())

    issues = []
    if len(refl) != EXPECTED_BANDS:
        issues.append(f"band_count_{len(refl)}_expected_{EXPECTED_BANDS}")
    if not np.isclose(result["wavelength_min"], EXPECTED_WL_MIN, atol=0.1):
        issues.append("unexpected_wavelength_min")
    if not np.isclose(result["wavelength_max"], EXPECTED_WL_MAX, atol=0.1):
        issues.append("unexpected_wavelength_max")
    if not result["wavelength_increasing"]:
        issues.append("wavelength_not_strictly_increasing")
    if result["nonfinite_count"]:
        issues.append("nonfinite_reflectance")
    if result["negative_count"]:
        issues.append("negative_reflectance")

    if result["unit_hint"] == "percent":
        # Percent values are expected before normalization; >1 is not an error.
        pass
    elif result["instrument"] == "ASD" and result["reflectance_max"] > 1.5:
        issues.append("ASD_values_above_fractional_reflectance_range")
    elif result["instrument"].startswith("SR-6500") and result["reflectance_max"] > 1.5:
        issues.append("SR_values_above_one_but_header_not_percent")

    if bad_numeric_rows:
        issues.append(f"ignored_numeric_looking_lines_{bad_numeric_rows}")

    result["parse_error"] = "; ".join(issues)
    return result


def load_metadata():
    if not WORKBOOK.exists():
        print(f"WARNING: Metadata workbook not found: {WORKBOOK}")
        return {}, None

    try:
        df = pd.read_excel(WORKBOOK, sheet_name="Lab spectra")
    except Exception as exc:
        print(f"WARNING: Could not read 'Lab spectra' sheet: {exc}")
        return {}, None

    name_col = next(
        (c for c in df.columns if str(c).strip().lower() in
         {"spectrum name", "spectrum_name", "filename", "file name"}),
        None
    )
    if name_col is None:
        candidates = [c for c in df.columns if "spectrum" in str(c).lower() or "file" in str(c).lower()]
        name_col = candidates[0] if candidates else None

    if name_col is None:
        print("WARNING: Could not identify the spectrum filename column in metadata.")
        return {}, df

    lookup = {}
    for _, row in df.iterrows():
        key = clean_name(row[name_col])
        if key:
            lookup.setdefault(key, row.to_dict())
    return lookup, df


def main():
    print("=" * 78)
    print("PCA V2 LOADING ERROR INVESTIGATION")
    print("=" * 78)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Raw data root: {RAW_ROOT}")
    print(f"Workbook     : {WORKBOOK}")

    if not RAW_ROOT.exists():
        print("\nERROR: Raw spectra directory does not exist.")
        print(f"Expected: {RAW_ROOT}")
        sys.exit(1)

    metadata_lookup, metadata_df = load_metadata()
    if metadata_df is not None:
        print(f"\nMetadata rows read: {len(metadata_df)}")
        print(f"Unique normalized metadata names: {len(metadata_lookup)}")
    else:
        print("\nMetadata matching will be skipped.")

    rows = []
    for category in CATEGORIES:
        folder = RAW_ROOT / category
        if not folder.exists():
            print(f"WARNING: Category folder missing: {folder}")
            continue
        files = sorted(p for p in folder.rglob("*") if p.is_file() and
                       (p.name.lower().endswith(".txt") or p.name.lower().endswith(".asd")
                        or p.name.lower().endswith(".sr")))
        for path in files:
            parsed = parse_numeric_spectrum(path)
            normalized = clean_name(path.name)
            # Try filename as-is, then remove common wrappers/suffixes.
            matched = normalized in metadata_lookup
            if not matched:
                alt = clean_name(path.stem)
                matched = alt in metadata_lookup
            rows.append({
                "category_folder": category,
                "filename": path.name,
                "relative_path": str(path.relative_to(PROJECT_ROOT)),
                "metadata_exact_match": matched,
                **parsed,
            })

    if not rows:
        print("\nNo raw spectrum files were found.")
        sys.exit(1)

    df = pd.DataFrame(rows)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    detail_path = OUTPUT_ROOT / "pca_v2_loading_diagnostic.csv"
    failures_path = OUTPUT_ROOT / "pca_v2_potential_loading_failures.csv"
    summary_path = OUTPUT_ROOT / "pca_v2_loading_summary.csv"

    # A diagnostic failure is any structural/metadata problem or parser issue.
    df["potential_loading_problem"] = (
        (~df["metadata_exact_match"]) |
        (df["band_count"] != EXPECTED_BANDS) |
        (~df["wavelength_increasing"]) |
        (df["nonfinite_count"] > 0) |
        (df["negative_count"] > 0) |
        (df["parse_error"].fillna("") != "")
    )
    failures = df[df["potential_loading_problem"]].copy()

    summary = (
        df.groupby(["category_folder", "instrument"], dropna=False)
          .agg(
              files=("filename", "count"),
              metadata_matches=("metadata_exact_match", "sum"),
              spectra_with_header=("header_found", "sum"),
              expected_band_files=("band_count", lambda x: int((x == EXPECTED_BANDS).sum())),
              files_with_problems=("potential_loading_problem", "sum"),
              mean_bands=("band_count", "mean"),
              maximum_reflectance=("reflectance_max", "max"),
          )
          .reset_index()
    )

    df.to_csv(detail_path, index=False)
    failures.to_csv(failures_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("INVENTORY")
    print("-" * 78)
    print(f"Total raw files inspected: {len(df)}")
    print(f"Potential loading problems: {len(failures)}")
    print(f"Files with exact metadata match: {int(df['metadata_exact_match'].sum())}")
    print(f"Files without exact metadata match: {int((~df['metadata_exact_match']).sum())}")
    print(f"Files with {EXPECTED_BANDS} bands: {int((df['band_count'] == EXPECTED_BANDS).sum())}")
    print(f"Files with no detected spectral header: {int((~df['header_found']).sum())}")

    print("\nFILES BY CATEGORY")
    print("-" * 78)
    cat = df.groupby("category_folder").size()
    for category, count in cat.items():
        print(f"{category:8s}: {count:4d}")

    print("\nFILES BY INSTRUMENT AND CATEGORY")
    print("-" * 78)
    print(summary.to_string(index=False))

    print("\nPOTENTIAL PROBLEM REASONS")
    print("-" * 78)
    reasons = []
    for _, row in failures.iterrows():
        parts = []
        if not row["metadata_exact_match"]:
            parts.append("metadata_no_exact_match")
        if row["band_count"] != EXPECTED_BANDS:
            parts.append(f"bands={row['band_count']}")
        if not row["header_found"]:
            parts.append("header_not_found")
        if row["nonfinite_count"] > 0:
            parts.append("nonfinite_values")
        if row["negative_count"] > 0:
            parts.append("negative_values")
        if str(row["parse_error"]).strip():
            parts.append(str(row["parse_error"]))
        reasons.extend(parts)

    if reasons:
        counts = pd.Series(reasons).value_counts().head(20)
        for reason, count in counts.items():
            print(f"{reason}: {count}")
    else:
        print("No structural or metadata problems detected by this independent audit.")

    print("\nFIRST 25 POTENTIAL PROBLEM FILES")
    print("-" * 78)
    if len(failures):
        cols = ["category_folder", "filename", "instrument",
                "metadata_exact_match", "band_count", "reflectance_min",
                "reflectance_max", "parse_error"]
        print(failures[cols].head(25).to_string(index=False, max_colwidth=55))
    else:
        print("None.")

    print("\nOUTPUT FILES")
    print("-" * 78)
    print(detail_path)
    print(failures_path)
    print(summary_path)

    print("\nIMPORTANT")
    print("-" * 78)
    print("This is an independent diagnostic audit, not a replay of PCA v2's exact loader.")
    print("A potential problem here does not automatically prove PCA v2 rejected that file.")
    print("Use the filenames and reasons to compare with the PCA v2 loader before changing it.")
    print("=" * 78)
    print("INVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()



