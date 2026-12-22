
from pathlib import Path
import argparse
import pandas as pd

CATEGORY_MAP = {
    "Li-minerals": "confirmed_lithium",
    "Training areas": "training_area_pegmatite",
    "Spectral confusion": "spectral_confuser",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to the Spectra list lab Excel workbook"
    )
    args = parser.parse_args()

    workbook = Path(args.metadata)

    if not workbook.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook}")

    frames = []

    for sheet, category in CATEGORY_MAP.items():
        df = pd.read_excel(workbook, sheet_name=sheet, header=1)

        # Standardize the spreadsheet's column names.
        df = df.iloc[:, :10].copy()
        df.columns = [
            "spectrum_name",
            "acquisition_equipment",
            "sample_type",
            "sample_conditions",
            "sample_face_type",
            "sample_color",
            "location",
            "x_coordinate",
            "y_coordinate",
            "observations",
        ]

        df = df.dropna(subset=["spectrum_name"]).copy()

        df["spectrum_name"] = (
            df["spectrum_name"].astype(str).str.strip()
        )

        # Convert metadata names to actual spectrum filenames.
        df["filename"] = df["spectrum_name"].apply(
            lambda name: name if name.lower().endswith(".txt")
            else name + ".txt"
        )

        df["category"] = category
        df["source_sheet"] = sheet

        frames.append(df)

    metadata = pd.concat(frames, ignore_index=True)

    # Check filename uniqueness.
    duplicates = metadata[
        metadata["filename"].duplicated(keep=False)
    ]

    output_dir = Path("outputs/three_category_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "three_category_metadata.csv"
    summary_path = output_dir / "category_summary.csv"
    location_path = output_dir / "location_category_summary.csv"
    duplicates_path = output_dir / "duplicate_metadata_names.csv"

    metadata.to_csv(metadata_path, index=False)

    summary = (
        metadata.groupby("category")
        .agg(
            spectra=("filename", "count"),
            locations=("location", "nunique"),
            sample_types=("sample_type", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)

    location_summary = (
        metadata.groupby(["location", "category"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    location_summary.to_csv(location_path, index=False)

    duplicates.to_csv(duplicates_path, index=False)

    print("\nTHREE-CATEGORY METADATA SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False))

    print("\nTOTAL RECORDS:", len(metadata))
    print("UNIQUE FILENAMES:", metadata["filename"].nunique())
    print("DUPLICATE FILENAMES:", len(duplicates))

    bajoca = metadata[
        metadata["location"].astype(str).str.strip().str.lower()
        == "bajoca open pit mine"
    ]

    print("\nBAJOCA CATEGORY CHECK")
    print(bajoca.groupby(
        ["category", "sample_type"]
    ).size().to_string())

    print("\nSaved files:")
    print(metadata_path)
    print(summary_path)
    print(location_path)
    print(duplicates_path)

    if len(duplicates) > 0:
        print("\nWARNING: Duplicate metadata filenames found.")
        print("Inspect duplicate_metadata_names.csv before proceeding.")
    else:
        print("\nSUCCESS: All metadata filenames are unique.")

if __name__ == "__main__":
    main()
