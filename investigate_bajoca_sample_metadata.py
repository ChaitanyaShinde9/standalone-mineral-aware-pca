
from pathlib import Path
import re

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
)

FIELD_ROOT = DATABASE_ROOT / "Field spectra" / "Raw"

LAB_ROOT = DATABASE_ROOT / "Lab spectra" / "Raw spectra"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "bajoca_metadata_investigation"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# TARGET SAMPLES
# ============================================================

TARGETS = [
    "TA.LP.BJ.472.2f",
    "TA.LP.BJ.472.3f",
]

# Search for related records sharing this sample identifier.
SAMPLE_PREFIX = "TA.LP.BJ.472"


# ============================================================
# NORMALIZE TEXT FOR MATCHING
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    text = str(value).strip().lower()

    text = text.replace("\\", "/")

    return text


def normalize_filename(value):

    text = normalize_text(value)

    # Remove common file extensions.
    for extension in [".txt", ".asd", ".sr", ".csv"]:
        if text.endswith(extension):
            text = text[:-len(extension)]

    return text


def contains_target(value):

    text = normalize_filename(value)

    return any(
        target.lower() in text
        for target in TARGETS
    )


def contains_sample_prefix(value):

    text = normalize_filename(value)

    return SAMPLE_PREFIX.lower() in text


# ============================================================
# FIND EXCEL WORKBOOKS
# ============================================================

def find_workbooks():

    search_roots = [
        DATABASE_ROOT,
        PROJECT_ROOT / "data",
    ]

    found = set()

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob("*.xlsx"):

            if path.name.startswith("~$"):
                continue

            found.add(path.resolve())

    # Prefer complete inventory and original metadata files.
    def priority(path):

        name = path.name.lower()

        if "spectra_list_complete_fixed" in name:
            return 0

        if "spectra_list_complete" in name:
            return 1

        if "spectra_list_lab" in name:
            return 2

        return 3

    return sorted(found, key=lambda p: (priority(p), str(p)))


# ============================================================
# SEARCH ALL EXCEL SHEETS
# ============================================================

def search_workbooks():

    matching_records = []
    workbook_errors = []

    workbooks = find_workbooks()

    print("\nWORKBOOKS FOUND")
    print("-" * 65)

    for workbook in workbooks:
        print(workbook)

    print(f"\nTotal workbooks: {len(workbooks)}")

    for workbook in workbooks:

        print(f"\nSearching: {workbook.name}")

        try:

            excel = pd.ExcelFile(workbook)

        except Exception as error:

            workbook_errors.append({
                "workbook": str(workbook),
                "error": str(error),
            })

            continue

        for sheet_name in excel.sheet_names:

            try:

                df = pd.read_excel(
                    workbook,
                    sheet_name=sheet_name
                )

                if df.empty:
                    continue

                # Search every column, preserving original data.
                row_matches = []

                for index, row in df.iterrows():

                    row_text = " | ".join(
                        normalize_text(value)
                        for value in row.values
                    )

                    exact_match = any(
                        contains_target(value)
                        for value in row.values
                    )

                    related_match = (
                        SAMPLE_PREFIX.lower() in row_text
                    )

                    if exact_match or related_match:

                        record = row.to_dict()

                        record["_source_workbook"] = str(workbook)

                        record["_source_sheet"] = sheet_name

                        record["_source_row"] = index + 2

                        record["_match_type"] = (
                            "Target filename match"
                            if exact_match
                            else "Related sample prefix"
                        )

                        row_matches.append(record)

                matching_records.extend(row_matches)

                if row_matches:

                    print(
                        f"  {sheet_name}: "
                        f"{len(row_matches)} matching records"
                    )

            except Exception as error:

                workbook_errors.append({
                    "workbook": str(workbook),
                    "sheet": sheet_name,
                    "error": str(error),
                })

    return matching_records, workbook_errors


# ============================================================
# SCAN RAW SPECTRAL FILES
# ============================================================

def scan_spectral_files():

    records = []

    folders = [
        ("Field", FIELD_ROOT / "L"),
        ("Field", FIELD_ROOT / "TA"),
        ("Lab", LAB_ROOT / "L"),
        ("Lab", LAB_ROOT / "SC"),
        ("Lab", LAB_ROOT / "TA"),
    ]

    for source_type, folder in folders:

        if not folder.exists():
            continue

        for file_path in sorted(folder.rglob("*")):

            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in [
                ".txt", ".asd", ".sr"
            ]:
                continue

            filename = normalize_filename(file_path.name)

            is_exact = any(
                target.lower() in filename
                for target in TARGETS
            )

            is_related = (
                SAMPLE_PREFIX.lower() in filename
            )

            if is_exact or is_related:

                records.append({

                    "source_type": source_type,

                    "category_folder": folder.name,

                    "filename": file_path.name,

                    "normalized_filename": filename,

                    "match_type": (
                        "Target"
                        if is_exact
                        else "Related sample identifier"
                    ),

                    "full_path": str(file_path),

                })

    return records


# ============================================================
# SEARCH FOR SAMPLE IDS IN RAW FILENAMES
# ============================================================

def extract_sample_identifier(filename):

    name = normalize_filename(filename)

    match = re.search(
        r"ta\.lp\.bj\.472[^/]*",
        name,
        flags=re.IGNORECASE
    )

    if match:
        return match.group(0)

    return ""


# ============================================================
# PREPARE OUTPUT TABLES
# ============================================================

def main():

    print("\nBAJOCA SAMPLE METADATA INVESTIGATION")
    print("=" * 70)

    print("\nTarget samples:")

    for target in TARGETS:
        print(f"  {target}")

    # --------------------------------------------------------
    # 1. SEARCH EXCEL WORKBOOKS
    # --------------------------------------------------------

    print("\n\n1. SEARCHING EXCEL METADATA")
    print("=" * 70)

    metadata_records, workbook_errors = search_workbooks()

    metadata_df = pd.DataFrame(metadata_records)

    if not metadata_df.empty:

        metadata_df.to_csv(
            OUTPUT_ROOT / "bajoca_metadata_matches.csv",
            index=False
        )

        metadata_df.to_excel(
            OUTPUT_ROOT / "bajoca_metadata_matches.xlsx",
            index=False
        )

        print(
            f"\nMetadata records found: {len(metadata_df)}"
        )

    else:

        print("\nNo matching metadata records found.")

        pd.DataFrame().to_csv(
            OUTPUT_ROOT / "bajoca_metadata_matches.csv",
            index=False
        )

    # --------------------------------------------------------
    # 2. SCAN RAW FILES
    # --------------------------------------------------------

    print("\n\n2. SEARCHING FIELD AND LAB SPECTRA")
    print("=" * 70)

    spectral_records = scan_spectral_files()

    spectral_df = pd.DataFrame(spectral_records)

    if not spectral_df.empty:

        spectral_df.to_csv(
            OUTPUT_ROOT / "bajoca_spectral_file_matches.csv",
            index=False
        )

        print(
            f"Related spectral files found: {len(spectral_df)}"
        )

        print("\nSpectral file matches:")

        print(
            spectral_df[
                [
                    "source_type",
                    "category_folder",
                    "filename",
                    "match_type",
                ]
            ].to_string(index=False)
        )

    else:

        print("No related raw spectral files found.")

    # --------------------------------------------------------
    # 3. TARGET FILE CHECK
    # --------------------------------------------------------

    print("\n\n3. TARGET FILE AVAILABILITY")
    print("=" * 70)

    availability_records = []

    for target in TARGETS:

        target_normalized = normalize_filename(target)

        matches = []

        if not spectral_df.empty:

            matches = spectral_df[
                spectral_df["normalized_filename"].str.contains(
                    re.escape(target_normalized),
                    case=False,
                    na=False
                )
            ].to_dict("records")

        availability_records.append({

            "target_sample": target,

            "matching_file_count": len(matches),

            "files_found": (
                "; ".join(
                    item["filename"]
                    for item in matches
                )
                if matches else "Not found"
            ),

            "source_types": (
                "; ".join(
                    sorted(set(
                        item["source_type"]
                        for item in matches
                    ))
                )
                if matches else "Not found"
            ),

        })

    availability_df = pd.DataFrame(availability_records)

    availability_df.to_csv(
        OUTPUT_ROOT / "bajoca_target_availability.csv",
        index=False
    )

    print(availability_df.to_string(index=False))

    # --------------------------------------------------------
    # 4. WORKBOOK ERRORS
    # --------------------------------------------------------

    errors_df = pd.DataFrame(workbook_errors)

    errors_df.to_csv(
        OUTPUT_ROOT / "workbook_read_errors.csv",
        index=False
    )

    # --------------------------------------------------------
    # 5. SUMMARY
    # --------------------------------------------------------

    print("\n\n4. INVESTIGATION SUMMARY")
    print("=" * 70)

    print(f"Excel workbooks searched: {len(find_workbooks())}")

    print(f"Matching metadata records: {len(metadata_df)}")

    print(f"Related spectral files: {len(spectral_df)}")

    print(f"Workbook errors: {len(errors_df)}")

    if not metadata_df.empty:

        print("\nMetadata source distribution:")

        print(
            metadata_df.groupby(
                ["_source_workbook", "_source_sheet"]
            ).size().to_string()
        )

    if not spectral_df.empty:

        print("\nSpectral file distribution:")

        print(
            spectral_df.groupby(
                ["source_type", "category_folder"]
            ).size().to_string()
        )

    print("\nOUTPUT FILES")
    print("-" * 70)

    for path in sorted(OUTPUT_ROOT.iterdir()):

        if path.is_file():
            print(path.name)

    print(f"\nOutput directory:\n{OUTPUT_ROOT}")

    print("\nInvestigation completed.")
    print(
        "Filename similarity or shared identifiers do not prove "
        "that records represent the same physical specimen."
    )


if __name__ == "__main__":
    main()
