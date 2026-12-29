
from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

WORKBOOK = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Spectra_list_complete_fixed.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "instrument_metadata_overlap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def identify_instrument(value):

    name = str(value).lower()

    if ".sr" in name:
        return "SR-6500"

    if ".asd" in name:
        return "ASD"

    return "Unknown"


def clean_value(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in [
        "", "nan", "none", "―", "-", "—", "n/a"
    ]:
        return ""

    return value


def normalize_text(value):

    value = clean_value(value).lower()

    return re.sub(r"\s+", " ", value)


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    if not WORKBOOK.exists():
        raise FileNotFoundError(
            f"Workbook not found: {WORKBOOK}"
        )

    df = pd.read_excel(
        WORKBOOK,
        sheet_name="Lab spectra"
    )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    required = [
        "Spectrum name",
        "Acquisition equipment",
        "Sample type",
        "Sample conditions",
        "Sample face type",
        "Sample color",
        "Location",
        "X",
        "Y"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Normalize metadata values.
    for column in required:
        if column != "Spectrum name":
            df[column] = df[column].apply(clean_value)

    df["instrument"] = df["Spectrum name"].apply(
        identify_instrument
    )

    # Keep TA records only.
    df = df[
        df["Spectrum name"].astype(str).str.startswith(
            "TA.", na=False
        )
    ].copy()

    return df


# ============================================================
# METADATA COMPLETENESS
# ============================================================

def calculate_completeness(df):

    fields = [
        "Acquisition equipment",
        "Sample type",
        "Sample conditions",
        "Sample face type",
        "Sample color",
        "Location",
        "X",
        "Y"
    ]

    rows = []

    for instrument in ["SR-6500", "ASD"]:

        subset = df[
            df["instrument"] == instrument
        ]

        for field in fields:

            valid = subset[field].apply(
                lambda value: clean_value(value) != ""
            ).sum()

            total = len(subset)

            rows.append({
                "instrument": instrument,
                "field": field,
                "total_records": total,
                "available_records": int(valid),
                "missing_records": int(total - valid),
                "completeness_percent": (
                    100 * valid / total if total else 0
                )
            })

    return pd.DataFrame(rows)


# ============================================================
# CATEGORY OVERLAP
# ============================================================

def calculate_category_overlap(df, field):

    rows = []

    for instrument in ["SR-6500", "ASD"]:

        subset = df[
            df["instrument"] == instrument
        ]

        counts = (
            subset[field]
            .replace("", np.nan)
            .dropna()
            .value_counts()
        )

        for value, count in counts.items():

            rows.append({
                "field": field,
                "value": value,
                "instrument": instrument,
                "count": int(count)
            })

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    pivot = result.pivot_table(
        index=["field", "value"],
        columns="instrument",
        values="count",
        fill_value=0
    ).reset_index()

    for instrument in ["SR-6500", "ASD"]:
        if instrument not in pivot.columns:
            pivot[instrument] = 0

    pivot["present_in_both"] = (
        (pivot["SR-6500"] > 0)
        & (pivot["ASD"] > 0)
    )

    return pivot


# ============================================================
# COORDINATE AUDIT
# ============================================================

def prepare_coordinates(df):

    result = df.copy()

    result["X_numeric"] = pd.to_numeric(
        result["X"],
        errors="coerce"
    )

    result["Y_numeric"] = pd.to_numeric(
        result["Y"],
        errors="coerce"
    )

    result["has_coordinates"] = (
        result["X_numeric"].notna()
        & result["Y_numeric"].notna()
    )

    return result


def find_shared_coordinates(df):

    valid = df[
        df["has_coordinates"]
    ].copy()

    if valid.empty:
        return pd.DataFrame()

    # Exact coordinate grouping.
    grouped = (
        valid.groupby(
            ["X_numeric", "Y_numeric"]
        )
        .agg(
            total_records=("Spectrum name", "count"),
            instruments=("instrument", lambda x: " | ".join(
                sorted(set(x))
            )),
            filenames=("Spectrum name", lambda x: " | ".join(x)),
            sample_types=("Sample type", lambda x: " | ".join(
                sorted(set(filter(None, x)))
            )),
            conditions=("Sample conditions", lambda x: " | ".join(
                sorted(set(filter(None, x)))
            )),
            locations=("Location", lambda x: " | ".join(
                sorted(set(filter(None, x)))
            ))
        )
        .reset_index()
    )

    shared = grouped[
        grouped["instruments"].str.contains("SR-6500")
        & grouped["instruments"].str.contains("ASD")
    ].copy()

    return shared


# ============================================================
# SAMPLE CHARACTERISTIC COMPARISON
# ============================================================

def compare_instrument_distributions(df):

    fields = [
        "Sample type",
        "Sample conditions",
        "Sample face type",
        "Sample color",
        "Location"
    ]

    rows = []

    for field in fields:

        sr_values = set(
            df.loc[
                df["instrument"] == "SR-6500",
                field
            ].apply(normalize_text)
        ) - {""}

        asd_values = set(
            df.loc[
                df["instrument"] == "ASD",
                field
            ].apply(normalize_text)
        ) - {""}

        common = sr_values & asd_values

        rows.append({
            "metadata_field": field,
            "sr6500_unique_values": len(sr_values),
            "asd_unique_values": len(asd_values),
            "common_values": len(common),
            "sr6500_only_values": len(sr_values - asd_values),
            "asd_only_values": len(asd_values - sr_values),
            "shared_values": " | ".join(sorted(common))
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("INSTRUMENT METADATA OVERLAP ANALYSIS")
    print("=" * 70)

    print(f"\nWorkbook:\n{WORKBOOK}")

    df = load_metadata()

    sr = df[df["instrument"] == "SR-6500"]
    asd = df[df["instrument"] == "ASD"]

    print("\nDATASET SUMMARY")
    print("-" * 70)

    print("TA metadata records:", len(df))
    print("SR-6500 records:", len(sr))
    print("ASD records:", len(asd))
    print(
        "Unknown instrument records:",
        (df["instrument"] == "Unknown").sum()
    )

    # --------------------------------------------------------
    # Completeness
    # --------------------------------------------------------

    completeness = calculate_completeness(df)

    completeness.to_csv(
        OUTPUT_DIR / "metadata_completeness.csv",
        index=False
    )

    print("\nMETADATA COMPLETENESS")
    print("-" * 70)

    print(
        completeness.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    # --------------------------------------------------------
    # Category overlap
    # --------------------------------------------------------

    category_tables = []

    for field in [
        "Sample type",
        "Sample conditions",
        "Sample face type",
        "Sample color",
        "Location"
    ]:

        table = calculate_category_overlap(df, field)

        if not table.empty:
            category_tables.append(table)

    if category_tables:

        category_overlap = pd.concat(
            category_tables,
            ignore_index=True
        )

    else:
        category_overlap = pd.DataFrame()

    category_overlap.to_csv(
        OUTPUT_DIR / "metadata_category_overlap.csv",
        index=False
    )

    print("\nSHARED METADATA CATEGORIES")
    print("-" * 70)

    if not category_overlap.empty:

        shared = category_overlap[
            category_overlap["present_in_both"]
        ]

        for field in [
            "Sample type",
            "Sample conditions",
            "Sample face type",
            "Location"
        ]:

            subset = shared[
                shared["field"] == field
            ]

            print(f"\n{field}:")

            if subset.empty:
                print("  No shared values.")
            else:
                for _, row in subset.iterrows():
                    print(
                        f"  {row['value']}: "
                        f"SR={int(row['SR-6500'])}, "
                        f"ASD={int(row['ASD'])}"
                    )

    # --------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------

    df = prepare_coordinates(df)

    coordinate_summary = []

    for instrument in ["SR-6500", "ASD"]:

        subset = df[
            df["instrument"] == instrument
        ]

        valid_count = subset[
            "has_coordinates"
        ].sum()

        coordinate_summary.append({
            "instrument": instrument,
            "total_records": len(subset),
            "records_with_coordinates": int(valid_count),
            "records_without_coordinates": int(
                len(subset) - valid_count
            )
        })

    coordinate_summary = pd.DataFrame(
        coordinate_summary
    )

    coordinate_summary.to_csv(
        OUTPUT_DIR / "coordinate_completeness.csv",
        index=False
    )

    print("\nCOORDINATE COMPLETENESS")
    print("-" * 70)

    print(
        coordinate_summary.to_string(index=False)
    )

    shared_coordinates = find_shared_coordinates(df)

    shared_coordinates.to_csv(
        OUTPUT_DIR / "shared_coordinate_candidates.csv",
        index=False
    )

    print("\nSHARED COORDINATE CANDIDATES")
    print("-" * 70)

    print("Shared coordinate groups:", len(shared_coordinates))

    if not shared_coordinates.empty:

        print(
            shared_coordinates.head(20).to_string(
                index=False,
                max_colwidth=45
            )
        )

    # --------------------------------------------------------
    # Distribution comparison
    # --------------------------------------------------------

    distributions = compare_instrument_distributions(df)

    distributions.to_csv(
        OUTPUT_DIR / "instrument_metadata_distributions.csv",
        index=False
    )

    print("\nINSTRUMENT METADATA DISTRIBUTIONS")
    print("-" * 70)

    print(
        distributions[
            [
                "metadata_field",
                "sr6500_unique_values",
                "asd_unique_values",
                "common_values"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nOUTPUT FILES")
    print("-" * 70)

    print("1. metadata_completeness.csv")
    print("2. metadata_category_overlap.csv")
    print("3. coordinate_completeness.csv")
    print("4. shared_coordinate_candidates.csv")
    print("5. instrument_metadata_distributions.csv")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nSCIENTIFIC CAUTION")
    print("-" * 70)

    print(
        "Shared location, sample type, or coordinates do not "
        "necessarily identify the same physical specimen."
    )

    print(
        "Use these results to guide metadata investigation, "
        "not to declare cross-instrument calibration pairs."
    )


if __name__ == "__main__":
    main()
