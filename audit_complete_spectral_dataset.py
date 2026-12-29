
from pathlib import Path
from collections import Counter, defaultdict
from openpyxl import load_workbook
import csv

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"

INPUT_WORKBOOK = DATA_ROOT / "Spectra_list_complete.xlsx"
print("AUDIT INPUT WORKBOOK:", INPUT_WORKBOOK.resolve())

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "complete_dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(filename, headers, rows):

    path = OUTPUT_DIR / filename

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Created:", path)


def normalise_name(name):

    name = str(name or "").strip().lower()

    if name.endswith(".sr.txt"):
        name = name[:-4]

    return name


def main():

    if not INPUT_WORKBOOK.exists():
        raise FileNotFoundError(
            "Run create_complete_spectra_list.py first."
        )

    wb = load_workbook(
        INPUT_WORKBOOK,
        data_only=True,
        read_only=True
    )

    ws = wb["All spectra"]

    rows = list(ws.iter_rows(values_only=True))

    headers = list(rows[0])
    records = [
        dict(zip(headers, row))
        for row in rows[1:]
        if row[0]
    ]

    wb.close()

    # --------------------------------------------------
    # BASIC COUNTS
    # --------------------------------------------------

    total = len(records)

    dataset_counts = Counter(
        r["Dataset type"] for r in records
    )

    folder_counts = Counter(
        r["Folder category"] for r in records
    )

    metadata_status_counts = Counter(
        r["Metadata status"] for r in records
    )

    instrument_counts = Counter(
        str(r["Acquisition equipment"]).strip()
        for r in records
        if r["Acquisition equipment"]
    )

    location_counts = Counter(
        r["Location"]
        for r in records
        if r["Location"]
    )

    sample_type_counts = Counter(
        r["Sample type"]
        for r in records
        if r["Sample type"]
    )

    # --------------------------------------------------
    # MISSING METADATA
    # --------------------------------------------------

    required_fields = [
        "Sample type",
        "Acquisition equipment",
        "Location",
        "Sample conditions",
    ]

    missing_rows = []

    for r in records:

        missing = [
            field for field in required_fields
            if not r.get(field)
        ]

        if missing:
            missing_rows.append({
                "Spectrum name": r["Spectrum name"],
                "Dataset type": r["Dataset type"],
                "Folder category": r["Folder category"],
                "Missing fields": ", ".join(missing),
                "Relative path": r["Relative path"],
            })

    write_csv(
        "missing_metadata.csv",
        [
            "Spectrum name",
            "Dataset type",
            "Folder category",
            "Missing fields",
            "Relative path",
        ],
        missing_rows
    )

    # --------------------------------------------------
    # DUPLICATE FILENAMES
    # --------------------------------------------------

    filename_groups = defaultdict(list)

    for r in records:
        key = normalise_name(r["Spectrum name"])
        filename_groups[key].append(r)

    duplicate_rows = []

    for key, group in filename_groups.items():

        if len(group) > 1:

            for r in group:
                duplicate_rows.append({
                    "Normalised filename": key,
                    "Spectrum name": r["Spectrum name"],
                    "Dataset type": r["Dataset type"],
                    "Relative path": r["Relative path"],
                })

    write_csv(
        "duplicate_filenames.csv",
        [
            "Normalised filename",
            "Spectrum name",
            "Dataset type",
            "Relative path",
        ],
        duplicate_rows
    )

    # --------------------------------------------------
    # REPEATED COORDINATE GROUPS
    # --------------------------------------------------

    coordinate_groups = defaultdict(list)

    for r in records:

        x = r.get("X")
        y = r.get("Y")
        location = r.get("Location")

        if x is None or y is None:
            continue

        try:
            key = (
                str(location).strip().lower(),
                round(float(x), 3),
                round(float(y), 3),
            )
        except (ValueError, TypeError):
            continue

        coordinate_groups[key].append(r)

    coordinate_rows = []

    for key, group in coordinate_groups.items():

        if len(group) > 1:

            for r in group:
                coordinate_rows.append({
                    "Location": r["Location"],
                    "X": r["X"],
                    "Y": r["Y"],
                    "Group size": len(group),
                    "Dataset type": r["Dataset type"],
                    "Folder category": r["Folder category"],
                    "Sample type": r["Sample type"],
                    "Spectrum name": r["Spectrum name"],
                    "Relative path": r["Relative path"],
                })

    write_csv(
        "repeated_coordinate_groups.csv",
        [
            "Location",
            "X",
            "Y",
            "Group size",
            "Dataset type",
            "Folder category",
            "Sample type",
            "Spectrum name",
            "Relative path",
        ],
        coordinate_rows
    )

    # --------------------------------------------------
    # CATEGORY MISMATCHES
    # --------------------------------------------------

    mismatch_rows = []

    for r in records:

        if r["Metadata status"] == "Category mismatch":

            mismatch_rows.append({
                "Spectrum name": r["Spectrum name"],
                "Folder category": r["Folder category"],
                "Metadata category": r["Metadata category"],
                "Dataset type": r["Dataset type"],
                "Relative path": r["Relative path"],
            })

    write_csv(
        "category_mismatches.csv",
        [
            "Spectrum name",
            "Folder category",
            "Metadata category",
            "Dataset type",
            "Relative path",
        ],
        mismatch_rows
    )

    # --------------------------------------------------
    # DATASET SUMMARY CSV
    # --------------------------------------------------

    summary_rows = []

    for dataset, count in dataset_counts.items():
        summary_rows.append({
            "Metric": f"{dataset} spectra",
            "Count": count,
        })

    for category, count in folder_counts.items():
        summary_rows.append({
            "Metric": f"Folder category: {category}",
            "Count": count,
        })

    for status, count in metadata_status_counts.items():
        summary_rows.append({
            "Metric": f"Metadata status: {status}",
            "Count": count,
        })

    for instrument, count in instrument_counts.items():
        summary_rows.append({
            "Metric": f"Instrument: {instrument}",
            "Count": count,
        })

    write_csv(
        "dataset_summary.csv",
        ["Metric", "Count"],
        summary_rows
    )

    # --------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------

    report = []

    report.append("COMPLETE SPECTRAL DATASET AUDIT")
    report.append("=" * 55)
    report.append(f"Total raw spectral files: {total}")
    report.append(f"Field spectra: {dataset_counts.get('Field', 0)}")
    report.append(f"Lab spectra: {dataset_counts.get('Lab', 0)}")
    report.append("")

    report.append("FOLDER CATEGORY DISTRIBUTION")
    report.append("-" * 40)

    for category, count in folder_counts.items():
        report.append(f"{category}: {count}")

    report.append("")
    report.append("METADATA STATUS")
    report.append("-" * 40)

    for status, count in metadata_status_counts.items():
        report.append(f"{status}: {count}")

    report.append("")
    report.append("INSTRUMENT DISTRIBUTION")
    report.append("-" * 40)

    for instrument, count in instrument_counts.items():
        report.append(f"{instrument}: {count}")

    report.append("")
    report.append("LOCATION DISTRIBUTION")
    report.append("-" * 40)

    for location, count in location_counts.items():
        report.append(f"{location}: {count}")

    report.append("")
    report.append("SAMPLE TYPE DISTRIBUTION")
    report.append("-" * 40)

    for sample_type, count in sample_type_counts.items():
        report.append(f"{sample_type}: {count}")

    report.append("")
    report.append("DATA QUALITY CHECKS")
    report.append("-" * 40)
    report.append(f"Records missing required metadata: {len(missing_rows)}")
    report.append(f"Duplicate filename records: {len(duplicate_rows)}")
    report.append(f"Records in repeated coordinate groups: {len(coordinate_rows)}")
    report.append(f"Category mismatch records: {len(mismatch_rows)}")
    report.append("")
    report.append("IMPORTANT NOTES")
    report.append("-" * 40)
    report.append(
        "Repeated coordinates do not prove identical physical specimens."
    )
    report.append(
        "Duplicate filenames must be checked using their full paths."
    )
    report.append(
        "Unmatched field files require metadata verification."
    )
    report.append(
        "Field and laboratory spectra must not be combined until "
        "wavelength grids and measurement conditions are checked."
    )
    report.append(
        "This inventory audit does not establish worldwide "
        "generalisation or satellite compatibility."
    )

    report_path = OUTPUT_DIR / "dataset_audit_report.txt"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "\n".join(report))
    print("\nAudit completed.")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
