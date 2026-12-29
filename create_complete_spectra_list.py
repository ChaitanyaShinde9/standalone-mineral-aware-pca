
from pathlib import Path
from collections import defaultdict, Counter
import re
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# Your actual folders are inside data/lithium_spectra/Database
DATA_ROOT = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"

INPUT_WORKBOOK = DATA_ROOT / "Spectra_list_complete.xlsx"
OUTPUT_WORKBOOK = DATA_ROOT / "Spectra_list_complete_fixed.xlsx"

RAW_FOLDERS = {
    "Field": {
        "L": DATA_ROOT / "Field spectra" / "Raw" / "L",
        "TA": DATA_ROOT / "Field spectra" / "Raw" / "TA",
    },
    "Lab": {
        "L": DATA_ROOT / "Lab spectra" / "Raw spectra" / "L",
        "SC": DATA_ROOT / "Lab spectra" / "Raw spectra" / "SC",
        "TA": DATA_ROOT / "Lab spectra" / "Raw spectra" / "TA",
    },
}

OUTPUT_COLUMNS = [
    "Spectrum name",
    "Dataset type",
    "Folder category",
    "Metadata category",
    "Acquisition equipment",
    "Sample type",
    "Sample conditions",
    "Sample face type",
    "Sample color",
    "Location",
    "X",
    "Y",
    "Observations",
    "Metadata status",
    "Relative path",
    "Absolute path",
]

METADATA_COLUMNS = [
    "Spectrum name",
    "Acquisition equipment",
    "Sample type",
    "Sample conditions",
    "Sample face type",
    "Sample color",
    "Location",
    "X",
    "Y",
    "Observations",
    "Metadata category",
]


# ============================================================
# FILENAME NORMALIZATION
# ============================================================

def normalize_filename(filename):
    """
    Normalize wrappers and extensions.

    Examples:
      L.Lep.AL.481.1.asd
      L.Lep.AL.481.1.asd.txt
      L.Lep.AL.481.1f.asd.txt

    The third form is handled separately as a Field alias.
    """

    name = Path(str(filename)).name.strip().lower()

    # Remove an outer .txt wrapper
    if name.endswith(".txt"):
        name = name[:-4]

    # Remove the actual spectrum extension
    for extension in (".asd", ".sr"):
        if name.endswith(extension):
            name = name[:-len(extension)]
            break

    return name.strip()


def field_alias(filename):
    """
    Field spectra sometimes contain an extra 'f' immediately
    before .asd, e.g. sample.1f.asd.txt.

    Return the equivalent name without that extra f.
    """

    name = normalize_filename(filename)

    # Remove only a final f from the normalized stem.
    if name.endswith("f"):
        return name[:-1]

    return None


# ============================================================
# LOAD ORIGINAL METADATA
# ============================================================

def load_metadata():
    if not INPUT_WORKBOOK.exists():
        raise FileNotFoundError(
            f"Input workbook not found:\n{INPUT_WORKBOOK}"
        )

    workbook = openpyxl.load_workbook(
        INPUT_WORKBOOK,
        data_only=True
    )

    if "Original metadata" not in workbook.sheetnames:
        raise ValueError(
            "The workbook does not contain an 'Original metadata' sheet."
        )

    sheet = workbook["Original metadata"]

    headers = [
        cell.value for cell in sheet[1]
    ]

    missing = [
        column for column in METADATA_COLUMNS
        if column not in headers
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    column_positions = {
        name: headers.index(name)
        for name in METADATA_COLUMNS
    }

    metadata_records = []

    for row in sheet.iter_rows(min_row=2, values_only=True):
        if not row or not row[column_positions["Spectrum name"]]:
            continue

        record = {
            column: row[position]
            for column, position in column_positions.items()
        }

        record["Spectrum name"] = str(
            record["Spectrum name"]
        ).strip()

        record["_normalized_name"] = normalize_filename(
            record["Spectrum name"]
        )

        metadata_records.append(record)

    print(f"Metadata records loaded: {len(metadata_records)}")

    return metadata_records, workbook


# ============================================================
# SCAN RAW SPECTRAL FILES
# ============================================================

def scan_raw_files():
    raw_records = []

    for dataset_type, categories in RAW_FOLDERS.items():

        for category, folder in categories.items():

            if not folder.exists():
                print(f"WARNING: Folder not found: {folder}")
                continue

            for file_path in sorted(folder.rglob("*")):

                if not file_path.is_file():
                    continue

                # Accept common raw spectrum file extensions.
                lower_name = file_path.name.lower()

                if not (
                    lower_name.endswith(".txt")
                    or lower_name.endswith(".asd")
                    or lower_name.endswith(".sr")
                ):
                    continue

                relative_path = file_path.relative_to(
                    DATA_ROOT
                )

                raw_records.append({
                    "Spectrum name": file_path.name,
                    "Dataset type": dataset_type,
                    "Folder category": category,
                    "Relative path": str(relative_path),
                    "Absolute path": str(file_path.resolve()),
                    "_exact_key": normalize_filename(file_path.name),
                    "_field_alias": (
                        field_alias(file_path.name)
                        if dataset_type == "Field"
                        else None
                    ),
                })

    print(f"Raw spectral files found: {len(raw_records)}")

    return raw_records


# ============================================================
# BUILD METADATA INDEX
# ============================================================

def build_metadata_index(metadata_records):
    index = defaultdict(list)

    for record_index, record in enumerate(metadata_records):
        key = record["_normalized_name"]
        index[key].append(record_index)

    return index


# ============================================================
# MATCH FILES WITHOUT FORCING AMBIGUOUS MATCHES
# ============================================================


def match_records(raw_records, metadata_records):
    metadata_index = build_metadata_index(metadata_records)

    matched_metadata = {}
    statuses = {}

    raw_key_counts = Counter(
        record["_exact_key"]
        for record in raw_records
    )

    # Track which metadata records have already been used.
    # Reuse is allowed for Field spectra when the Lab record
    # has already been matched to the same sample metadata.
    used_metadata = set()

    # --------------------------------------------------------
    # PASS 1: Exact filename matches
    # --------------------------------------------------------

    for raw_index, raw in enumerate(raw_records):

        key = raw["_exact_key"]
        candidates = metadata_index.get(key, [])

        if raw_key_counts[key] > 1:
            statuses[raw_index] = "Duplicate raw filename"
            continue

        if len(candidates) > 1:
            statuses[raw_index] = "Ambiguous metadata match"
            continue

        if len(candidates) == 1:

            metadata_index_value = candidates[0]

            if metadata_index_value in used_metadata:
                statuses[raw_index] = (
                    "Metadata record already assigned"
                )
                continue

            matched_metadata[raw_index] = metadata_index_value
            used_metadata.add(metadata_index_value)

            statuses[raw_index] = "Matched - exact"

    # --------------------------------------------------------
    # PASS 2: Field-only filename alias matches
    # --------------------------------------------------------

    for raw_index, raw in enumerate(raw_records):

        if raw_index in matched_metadata:
            continue

        if raw_index in statuses:
            continue

        if raw["Dataset type"] != "Field":
            continue

        alias = raw["_field_alias"]

        if not alias:
            continue

        candidates = metadata_index.get(alias, [])

        if len(candidates) > 1:
            statuses[raw_index] = "Ambiguous Field alias"
            continue

        if len(candidates) == 1:

            metadata_index_value = candidates[0]

            # Reuse is permitted for Field spectra.
            # Keep the record separate from the Lab spectrum.
            if metadata_index_value in used_metadata:
                statuses[raw_index] = (
                    "Matched - shared sample metadata"
                )
            else:
                statuses[raw_index] = (
                    "Matched - Field alias"
                )

            matched_metadata[raw_index] = metadata_index_value
            used_metadata.add(metadata_index_value)

    # --------------------------------------------------------
    # PASS 3: Mark remaining files
    # --------------------------------------------------------

    for raw_index in range(len(raw_records)):

        if raw_index not in statuses:
            statuses[raw_index] = "No metadata match"

    return matched_metadata, statuses



# ============================================================
# BUILD OUTPUT ROWS
# ============================================================

def build_output_rows(
    raw_records,
    metadata_records,
    matched_metadata,
    statuses
):
    output_rows = []

    for raw_index, raw in enumerate(raw_records):

        metadata = None

        if raw_index in matched_metadata:
            metadata = metadata_records[
                matched_metadata[raw_index]
            ]

        row = {
            "Spectrum name": raw["Spectrum name"],
            "Dataset type": raw["Dataset type"],
            "Folder category": raw["Folder category"],
            "Metadata category": None,
            "Acquisition equipment": None,
            "Sample type": None,
            "Sample conditions": None,
            "Sample face type": None,
            "Sample color": None,
            "Location": None,
            "X": None,
            "Y": None,
            "Observations": None,
            "Metadata status": statuses[raw_index],
            "Relative path": raw["Relative path"],
            "Absolute path": raw["Absolute path"],
        }

        if metadata is not None:

            row["Metadata category"] = metadata.get(
                "Metadata category"
            )

            row["Acquisition equipment"] = metadata.get(
                "Acquisition equipment"
            )

            row["Sample type"] = metadata.get(
                "Sample type"
            )

            row["Sample conditions"] = metadata.get(
                "Sample conditions"
            )

            row["Sample face type"] = metadata.get(
                "Sample face type"
            )

            row["Sample color"] = metadata.get(
                "Sample color"
            )

            row["Location"] = metadata.get(
                "Location"
            )

            row["X"] = metadata.get("X")
            row["Y"] = metadata.get("Y")

            row["Observations"] = metadata.get(
                "Observations"
            )

        output_rows.append(row)

    return output_rows


# ============================================================
# SAVE EXCEL WORKBOOK
# ============================================================

def write_sheet(workbook, sheet_name, rows):
    sheet = workbook.create_sheet(sheet_name)

    sheet.append(OUTPUT_COLUMNS)

    for row in rows:
        sheet.append([
            row.get(column)
            for column in OUTPUT_COLUMNS
        ])

    # Header formatting
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            "solid",
            fgColor="244062"
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    # Column widths
    for column_number, column_name in enumerate(
        OUTPUT_COLUMNS,
        start=1
    ):
        width = min(max(len(column_name) + 3, 15), 45)

        sheet.column_dimensions[
            get_column_letter(column_number)
        ].width = width

    return sheet


def save_workbook(
    original_workbook,
    output_rows,
    metadata_records
):
    # Keep only the original metadata sheet in the new workbook.
    for sheet_name in list(original_workbook.sheetnames):
        if sheet_name != "Original metadata":
            del original_workbook[sheet_name]

    all_rows = output_rows

    field_rows = [
        row for row in all_rows
        if row["Dataset type"] == "Field"
    ]

    lab_rows = [
        row for row in all_rows
        if row["Dataset type"] == "Lab"
    ]

    unmatched_rows = [
        row for row in all_rows
        if not row["Metadata status"].startswith("Matched")
    ]

    write_sheet(original_workbook, "All spectra", all_rows)
    write_sheet(original_workbook, "Field spectra", field_rows)
    write_sheet(original_workbook, "Lab spectra", lab_rows)
    write_sheet(original_workbook, "Unmatched files", unmatched_rows)

    original_workbook.save(OUTPUT_WORKBOOK)

    print("\nWorkbook saved:")
    print(OUTPUT_WORKBOOK)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("COMPLETE SPECTRAL INVENTORY - UPDATED MATCHING")
    print("=" * 60)

    metadata_records, workbook = load_metadata()

    raw_records = scan_raw_files()

    matched_metadata, statuses = match_records(
        raw_records,
        metadata_records
    )

    output_rows = build_output_rows(
        raw_records,
        metadata_records,
        matched_metadata,
        statuses
    )

    save_workbook(
        workbook,
        output_rows,
        metadata_records
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nINVENTORY SUMMARY")
    print("-" * 60)

    print(f"Total raw files: {len(raw_records)}")
    print(
        "Field files:",
        sum(r["Dataset type"] == "Field" for r in raw_records)
    )
    print(
        "Lab files:",
        sum(r["Dataset type"] == "Lab" for r in raw_records)
    )

    print("\nMATCHING STATUS")
    print("-" * 60)

    status_counts = Counter(statuses.values())

    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    print("\nDATASET CATEGORY COUNTS")
    print("-" * 60)

    for dataset_type in ("Field", "Lab"):
        count = sum(
            row["Dataset type"] == dataset_type
            for row in output_rows
        )
        print(f"{dataset_type}: {count}")

    print("\nExpected total from your previous inventory: 415")
    print(f"Actual total scanned: {len(raw_records)}")

    if len(raw_records) != 415:
        print(
            "\nWARNING: The scanned total is not 415. "
            "Check the folder paths and file extensions."
        )

    print("\nCompleted.")


if __name__ == "__main__":
    main()
