
from pathlib import Path
import re
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"

SPECTRA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "normalized_lab_spectra"
    / "TA"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "instrument_metadata_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def normalize(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = value.replace("\\", "/")

    return re.sub(r"[^a-z0-9]", "", value)


def get_instrument(filename):

    name = filename.lower()

    if ".sr." in name:
        return "SR-6500"

    if ".asd." in name:
        return "ASD"

    return "Unknown"


def get_sample_tokens(filename):

    name = filename.lower()

    if name.endswith(".txt"):
        name = name[:-4]

    if name.endswith(".sr"):
        name = name[:-3]
    elif name.endswith(".asd"):
        name = name[:-4]

    # Keep the individual filename components.
    return [
        token for token in re.split(r"[._-]+", name)
        if token
    ]


def find_workbooks():

    return sorted(
        DATA_ROOT.rglob("Spectra_list*.xlsx")
    )


# ============================================================
# LOAD SPECTRAL FILE INVENTORY
# ============================================================

def load_spectral_inventory():

    rows = []

    for path in sorted(SPECTRA_DIR.glob("*")):

        if not path.is_file():
            continue

        instrument = get_instrument(path.name)

        if instrument == "Unknown":
            continue

        rows.append({
            "filename": path.name,
            "instrument": instrument,
            "normalized_filename": normalize(path.name),
            "tokens": get_sample_tokens(path.name)
        })

    return pd.DataFrame(rows)


# ============================================================
# INSPECT EXCEL WORKBOOKS
# ============================================================

def inspect_workbooks(workbooks):

    overview = []
    loaded_sheets = []

    for workbook in workbooks:

        print("\n" + "=" * 70)
        print("WORKBOOK:", workbook.name)
        print("=" * 70)

        try:
            excel = pd.ExcelFile(workbook)

        except Exception as exc:
            print("Could not open workbook:", exc)
            continue

        for sheet in excel.sheet_names:

            try:
                df = pd.read_excel(
                    workbook,
                    sheet_name=sheet
                )

                df.columns = [
                    str(c).strip()
                    for c in df.columns
                ]

                overview.append({
                    "workbook": workbook.name,
                    "sheet": sheet,
                    "row_count": len(df),
                    "column_count": len(df.columns),
                    "columns": " | ".join(df.columns)
                })

                loaded_sheets.append({
                    "workbook": workbook.name,
                    "sheet": sheet,
                    "data": df
                })

                print(f"\nSheet: {sheet}")
                print("Rows:", len(df))
                print("Columns:", len(df.columns))

                print("Column names:")
                for column in df.columns:
                    print(" -", column)

                # Show likely useful metadata columns.
                likely_columns = [
                    c for c in df.columns
                    if any(
                        word in c.lower()
                        for word in [
                            "sample", "file", "name", "id",
                            "location", "site", "instrument",
                            "spectrum", "specimen", "coordinate",
                            "x", "y", "category", "mineral"
                        ]
                    )
                ]

                if likely_columns and len(df) > 0:

                    print("\nPreview of potentially useful fields:")

                    print(
                        df[likely_columns].head(3).to_string(
                            index=False,
                            max_colwidth=35
                        )
                    )

            except Exception as exc:

                print(
                    f"Error reading sheet {sheet}: {exc}"
                )

    overview_df = pd.DataFrame(overview)

    overview_path = OUTPUT_DIR / "metadata_workbook_overview.csv"

    overview_df.to_csv(
        overview_path,
        index=False
    )

    return loaded_sheets, overview_df


# ============================================================
# SEARCH FILENAME REFERENCES IN METADATA
# ============================================================

def search_metadata(inventory, loaded_sheets):

    matches = []

    for sheet_info in loaded_sheets:

        workbook_name = sheet_info["workbook"]
        sheet_name = sheet_info["sheet"]
        df = sheet_info["data"]

        if df.empty:
            continue

        for row_number, row in df.iterrows():

            row_values = []

            for column, value in row.items():

                if pd.isna(value):
                    continue

                row_values.append({
                    "column": str(column),
                    "value": str(value).strip(),
                    "normalized": normalize(value)
                })

            combined_text = " ".join(
                item["normalized"] for item in row_values
            )

            for _, spectrum in inventory.iterrows():

                filename = spectrum["filename"]
                sample_tokens = spectrum["tokens"]

                # Search exact normalized filename first.
                exact_filename_match = (
                    normalize(filename) in combined_text
                )

                # Search meaningful filename components.
                # Ignore very short generic tokens.
                useful_tokens = [
                    token for token in sample_tokens
                    if len(token) >= 4
                ]

                matched_tokens = [
                    token for token in useful_tokens
                    if normalize(token) in combined_text
                ]

                if exact_filename_match or len(matched_tokens) >= 2:

                    matching_fields = []

                    for item in row_values:

                        if (
                            exact_filename_match
                            or any(
                                normalize(token) in item["normalized"]
                                for token in matched_tokens
                            )
                        ):
                            matching_fields.append(
                                f"{item['column']}={item['value']}"
                            )

                    matches.append({
                        "filename": filename,
                        "instrument": spectrum["instrument"],
                        "workbook": workbook_name,
                        "sheet": sheet_name,
                        "excel_row": row_number + 2,
                        "exact_filename_reference": exact_filename_match,
                        "matched_tokens": " | ".join(matched_tokens),
                        "matching_metadata_fields": " ; ".join(
                            matching_fields
                        )
                    })

    return pd.DataFrame(matches)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("INSTRUMENT METADATA INVESTIGATION")
    print("=" * 70)

    print("\nData directory:")
    print(DATA_ROOT)

    if not DATA_ROOT.exists():
        print("\nERROR: Data directory not found.")
        return

    inventory = load_spectral_inventory()

    print("\nSPECTRAL FILE INVENTORY")
    print("-" * 70)

    print("Total files:", len(inventory))

    if inventory.empty:
        print("No SR-6500 or ASD files found.")
        return

    print(
        "SR-6500:",
        (inventory["instrument"] == "SR-6500").sum()
    )

    print(
        "ASD:",
        (inventory["instrument"] == "ASD").sum()
    )

    workbooks = find_workbooks()

    print("\nMETADATA WORKBOOKS FOUND")
    print("-" * 70)

    for workbook in workbooks:
        print(workbook)

    if not workbooks:
        print(
            "\nERROR: No Spectra_list*.xlsx workbooks found "
            "inside the data directory."
        )
        print(
            "Check that the original metadata workbook is "
            "inside the project's data folder."
        )
        return

    loaded_sheets, overview = inspect_workbooks(workbooks)

    print("\nMETADATA SEARCH")
    print("-" * 70)

    matches = search_metadata(
        inventory,
        loaded_sheets
    )

    match_path = (
        OUTPUT_DIR / "spectral_metadata_matches.csv"
    )

    matches.to_csv(
        match_path,
        index=False
    )

    if matches.empty:

        print("No filename references were detected.")

    else:

        print("Metadata reference records:", len(matches))

        print(
            "Files referenced:",
            matches["filename"].nunique()
        )

        print(
            "SR-6500 files referenced:",
            matches.loc[
                matches["instrument"] == "SR-6500",
                "filename"
            ].nunique()
        )

        print(
            "ASD files referenced:",
            matches.loc[
                matches["instrument"] == "ASD",
                "filename"
            ].nunique()
        )

        exact = matches[
            matches["exact_filename_reference"] == True
        ]

        print(
            "Exact filename references:",
            len(exact)
        )

        print("\nFIRST 20 METADATA REFERENCES")

        print(
            matches.head(20).to_string(
                index=False,
                max_colwidth=50
            )
        )

    print("\n" + "=" * 70)
    print("INVESTIGATION COMPLETED")
    print("=" * 70)

    print("\nOUTPUT FILES")
    print("-" * 70)

    print("1. metadata_workbook_overview.csv")
    print("2. spectral_metadata_matches.csv")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSCIENTIFIC NOTE")
    print("-" * 70)

    print(
        "A metadata filename reference or shared location "
        "does not prove that two measurements came from "
        "the same physical specimen."
    )


if __name__ == "__main__":
    main()
