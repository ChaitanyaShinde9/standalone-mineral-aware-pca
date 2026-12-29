
from pathlib import Path
from difflib import SequenceMatcher
import re
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"

INPUT_FILE = DATA_ROOT / "Spectra_list_complete_fixed.xlsx"
OUTPUT_FILE = DATA_ROOT / "unmatched_spectra_investigation.xlsx"


# ============================================================
# FILENAME NORMALIZATION
# ============================================================

def normalize_name(filename):

    name = Path(str(filename)).name.lower().strip()

    if name.endswith(".txt"):
        name = name[:-4]

    for extension in [".asd", ".sr"]:
        if name.endswith(extension):
            name = name[:-len(extension)]
            break

    # Remove extra Field suffix, e.g. 483.1f -> 483.1
    if name.endswith("f"):
        name = name[:-1]

    return name


def similarity_score(name1, name2):

    name1 = normalize_name(name1)
    name2 = normalize_name(name2)

    return round(
        SequenceMatcher(None, name1, name2).ratio() * 100,
        2
    )


# ============================================================
# LOAD WORKBOOK
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Workbook not found: {INPUT_FILE}"
        )

    workbook = openpyxl.load_workbook(
        INPUT_FILE,
        data_only=True
    )

    if "Unmatched files" not in workbook.sheetnames:
        raise ValueError("Unmatched files sheet not found.")

    if "Original metadata" not in workbook.sheetnames:
        raise ValueError("Original metadata sheet not found.")

    unmatched_sheet = workbook["Unmatched files"]
    metadata_sheet = workbook["Original metadata"]

    unmatched_headers = [
        cell.value for cell in unmatched_sheet[1]
    ]

    metadata_headers = [
        cell.value for cell in metadata_sheet[1]
    ]

    unmatched_records = []

    for values in unmatched_sheet.iter_rows(
        min_row=2,
        values_only=True
    ):
        if not values[0]:
            continue

        unmatched_records.append(
            dict(zip(unmatched_headers, values))
        )

    metadata_records = []

    for values in metadata_sheet.iter_rows(
        min_row=2,
        values_only=True
    ):
        if not values[0]:
            continue

        metadata_records.append(
            dict(zip(metadata_headers, values))
        )

    return unmatched_records, metadata_records


# ============================================================
# FIND POSSIBLE METADATA CANDIDATES
# ============================================================

def find_candidates(unmatched, metadata, limit=5):

    filename = unmatched["Spectrum name"]

    candidates = []

    for record in metadata:

        metadata_name = record.get("Spectrum name")

        if not metadata_name:
            continue

        score = similarity_score(
            filename,
            metadata_name
        )

        candidates.append({
            "Candidate metadata name": metadata_name,
            "Similarity score (%)": score,
            "Location": record.get("Location"),
            "Sample type": record.get("Sample type"),
            "Equipment": record.get("Acquisition equipment"),
            "Sample conditions": record.get("Sample conditions"),
            "X": record.get("X"),
            "Y": record.get("Y"),
            "Observations": record.get("Observations"),
            "Verification status": "MANUAL VERIFICATION REQUIRED"
        })

    candidates.sort(
        key=lambda x: x["Similarity score (%)"],
        reverse=True
    )

    return candidates[:limit]


# ============================================================
# CREATE REPORT
# ============================================================

def create_report(unmatched_records, metadata_records):

    workbook = openpyxl.Workbook()

    summary = workbook.active
    summary.title = "Summary"

    summary.append(["Unmatched Spectra Investigation"])
    summary.append(["Total unmatched files", len(unmatched_records)])
    summary.append([
        "Field unmatched",
        sum(
            r.get("Dataset type") == "Field"
            for r in unmatched_records
        )
    ])
    summary.append([
        "Lab unmatched",
        sum(
            r.get("Dataset type") == "Lab"
            for r in unmatched_records
        )
    ])
    summary.append([])
    summary.append([
        "Important",
        "Candidate suggestions are not confirmed matches."
    ])

    detail = workbook.create_sheet("Candidate analysis")

    headers = [
        "Unmatched filename",
        "Dataset type",
        "Folder category",
        "Unmatched relative path",
        "Candidate rank",
        "Candidate metadata name",
        "Similarity score (%)",
        "Location",
        "Sample type",
        "Equipment",
        "Sample conditions",
        "X",
        "Y",
        "Observations",
        "Verification status"
    ]

    detail.append(headers)

    for unmatched in unmatched_records:

        candidates = find_candidates(
            unmatched,
            metadata_records
        )

        if not candidates:

            detail.append([
                unmatched.get("Spectrum name"),
                unmatched.get("Dataset type"),
                unmatched.get("Folder category"),
                unmatched.get("Relative path"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                "NO CANDIDATES FOUND"
            ])

            continue

        for rank, candidate in enumerate(
            candidates,
            start=1
        ):

            detail.append([
                unmatched.get("Spectrum name"),
                unmatched.get("Dataset type"),
                unmatched.get("Folder category"),
                unmatched.get("Relative path"),
                rank,
                candidate["Candidate metadata name"],
                candidate["Similarity score (%)"],
                candidate["Location"],
                candidate["Sample type"],
                candidate["Equipment"],
                candidate["Sample conditions"],
                candidate["X"],
                candidate["Y"],
                candidate["Observations"],
                candidate["Verification status"]
            ])

    # Formatting
    for sheet in [summary, detail]:

        sheet.freeze_panes = "A2"

        for cell in sheet[1]:

            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )

            cell.fill = PatternFill(
                "solid",
                fgColor="244062"
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        sheet.auto_filter.ref = sheet.dimensions

        for column in sheet.columns:

            max_length = max(
                len(str(cell.value or ""))
                for cell in column
            )

            letter = get_column_letter(
                column[0].column
            )

            sheet.column_dimensions[letter].width = min(
                max(max_length + 3, 15),
                45
            )

    workbook.save(OUTPUT_FILE)

    print("\nINVESTIGATION REPORT CREATED")
    print("-----------------------------------")
    print("Unmatched files:", len(unmatched_records))
    print("Metadata records:", len(metadata_records))
    print("Output:", OUTPUT_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("READING COMPLETE SPECTRAL WORKBOOK...")

    unmatched, metadata = load_data()

    print("Unmatched files:", len(unmatched))
    print("Metadata records:", len(metadata))

    create_report(unmatched, metadata)


if __name__ == "__main__":
    main()

