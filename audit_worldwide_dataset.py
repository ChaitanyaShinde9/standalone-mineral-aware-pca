"""
Worldwide dataset readiness audit for the standalone mineral-aware PCA project.

Run from the project root:
    python audit_worldwide_dataset.py

Or provide a different metadata file:
    python audit_worldwide_dataset.py --metadata "outputs/three_category_evaluation/three_category_metadata.csv"

Outputs are written to:
    outputs/worldwide_dataset_audit/
"""

from pathlib import Path
import argparse
import pandas as pd


REQUIRED_COLUMNS = [
    "spectrum_name",
    "acquisition_equipment",
    "sample_type",
    "sample_conditions",
    "sample_face_type",
    "sample_color",
    "location",
    "x_coordinate",
    "y_coordinate",
    "filename",
    "category",
    "source_sheet",
]


def clean_text(series):
    return series.fillna("Missing").astype(str).str.strip().replace("", "Missing")


def save_group_summary(df, group_columns, output_path):
    summary = (
        df.groupby(group_columns, dropna=False)
        .size()
        .reset_index(name="spectrum_count")
        .sort_values("spectrum_count", ascending=False)
    )
    summary.to_csv(output_path, index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit spectral dataset diversity and metadata completeness.")
    parser.add_argument(
        "--metadata",
        default="outputs/three_category_evaluation/three_category_metadata.csv",
        help="Path to three_category_metadata.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/worldwide_dataset_audit",
        help="Directory for audit outputs",
    )
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            "Run this script from the project root or pass --metadata with the correct path."
        )

    df = pd.read_csv(metadata_path)

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Metadata is missing required columns: {missing_columns}")

    # Normalize text fields for reliable grouping.
    text_columns = [
        "spectrum_name", "acquisition_equipment", "sample_type",
        "sample_conditions", "sample_face_type", "sample_color",
        "location", "filename", "category", "source_sheet"
    ]
    for col in text_columns:
        df[col] = clean_text(df[col])

    for col in ["x_coordinate", "y_coordinate"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1. Category/mineral distribution.
    mineral_distribution = save_group_summary(
        df, ["category", "sample_type"], output_dir / "mineral_distribution.csv"
    )

    # 2. Geographical distribution.
    geographical_distribution = save_group_summary(
        df, ["location", "category"], output_dir / "geographical_distribution.csv"
    )

    # 3. Instrument distribution.
    instrument_distribution = save_group_summary(
        df, ["acquisition_equipment", "category"], output_dir / "instrument_distribution.csv"
    )

    # 4. Sample condition distribution.
    condition_distribution = save_group_summary(
        df, ["sample_conditions", "category"], output_dir / "condition_distribution.csv"
    )

    # 5. Missing and suspicious geographical metadata.
    df["missing_x"] = df["x_coordinate"].isna()
    df["missing_y"] = df["y_coordinate"].isna()
    df["missing_any_coordinate"] = df["missing_x"] | df["missing_y"]

    geographical_gaps = df.loc[
        df["missing_any_coordinate"],
        ["filename", "category", "sample_type", "location", "x_coordinate", "y_coordinate"]
    ].copy()
    geographical_gaps.to_csv(output_dir / "geographical_data_gaps.csv", index=False)

    # 6. Candidate repeated-coordinate groups. Same coordinates do NOT prove
    # same physical specimen; this output is for manual metadata review only.
    valid_xy = df.dropna(subset=["x_coordinate", "y_coordinate"]).copy()
    coordinate_groups = (
        valid_xy.groupby(["location", "x_coordinate", "y_coordinate"], dropna=False)
        .agg(
            spectrum_count=("filename", "size"),
            categories=("category", lambda x: " | ".join(sorted(set(x)))),
            sample_types=("sample_type", lambda x: " | ".join(sorted(set(x)))),
            filenames=("filename", lambda x: " | ".join(sorted(set(x)))),
        )
        .reset_index()
    )
    coordinate_groups = coordinate_groups[coordinate_groups["spectrum_count"] > 1]
    coordinate_groups.to_csv(output_dir / "repeated_coordinate_groups.csv", index=False)

    # 7. Exact duplicate identifiers.
    duplicate_filenames = df[df.duplicated("filename", keep=False)].sort_values("filename")
    duplicate_filenames.to_csv(output_dir / "duplicate_filenames.csv", index=False)

    # Summary statistics.
    category_counts = df["category"].value_counts().to_dict()
    location_counts = df["location"].nunique()
    instrument_counts = df["acquisition_equipment"].value_counts().to_dict()
    condition_counts = df["sample_conditions"].value_counts().to_dict()
    missing_x = int(df["x_coordinate"].isna().sum())
    missing_y = int(df["y_coordinate"].isna().sum())
    missing_either = int((df["x_coordinate"].isna() | df["y_coordinate"].isna()).sum())

    # Location count by category helps reveal categories confined to one site.
    category_location_counts = (
        df.groupby("category")["location"].nunique().to_dict()
    )
    location_category_counts = (
        df.groupby("category")["location"].nunique().sort_values()
    )

    lines = [
        "WORLDWIDE LITHIUM DATASET READINESS AUDIT",
        "=" * 48,
        f"Metadata file: {metadata_path}",
        f"Total spectral records: {len(df)}",
        f"Unique filenames: {df['filename'].nunique()}",
        f"Duplicate filename rows: {len(duplicate_filenames)}",
        f"Unique named locations: {location_counts}",
        "",
        "CATEGORY COUNTS",
        "-" * 30,
    ]
    for key, value in sorted(category_counts.items()):
        lines.append(f"{key}: {value}")

    lines += ["", "NUMBER OF LOCATIONS REPRESENTED PER CATEGORY", "-" * 30]
    for key, value in sorted(category_location_counts.items()):
        lines.append(f"{key}: {value}")

    lines += ["", "ACQUISITION INSTRUMENT COUNTS", "-" * 30]
    for key, value in sorted(instrument_counts.items()):
        lines.append(f"{key}: {value}")

    lines += ["", "SAMPLE CONDITION COUNTS", "-" * 30]
    for key, value in sorted(condition_counts.items()):
        lines.append(f"{key}: {value}")

    lines += [
        "",
        "GEOGRAPHICAL METADATA COMPLETENESS",
        "-" * 30,
        f"Missing X coordinates: {missing_x}",
        f"Missing Y coordinates: {missing_y}",
        f"Missing either coordinate: {missing_either}",
        f"Repeated-coordinate groups: {len(coordinate_groups)}",
        "",
        "INTERPRETATION / READINESS FLAGS",
        "-" * 30,
    ]

    if location_counts < 10:
        lines.append("- Fewer than 10 named locations are represented; geographical diversity is limited.")
    else:
        lines.append("- Multiple named locations are represented, but location count alone does not establish worldwide diversity.")

    for category, count in sorted(category_location_counts.items()):
        if count <= 1:
            lines.append(
                f"- {category} occurs at only {count} location(s); performance on unseen locations cannot be established for this category."
            )

    if missing_either:
        lines.append(
            f"- {missing_either} records have incomplete coordinates; location names may still support grouped evaluation."
        )
    if len(duplicate_filenames):
        lines.append("- Duplicate filenames exist; resolve these before model evaluation.")
    else:
        lines.append("- No duplicate filenames were detected.")

    lines += [
        "- The metadata contains named locations and coordinates, but does not provide a country/continent field.",
        "- Do not interpret multiple spectra as independent specimens without specimen-level identifiers.",
        "- Same-coordinate records may be repeated measurements, nearby faces, or separate samples; metadata review is required.",
        "- The current metadata alone cannot establish worldwide generalization.",
        "- Laboratory spectra must be harmonized to the target satellite sensor before satellite-image detection claims are made.",
        "",
        "IMPORTANT",
        "This is a metadata diversity audit, not a model-performance evaluation.",
        "A spectrum count is not the same as an independent specimen count or an independent geological-region count.",
    ]

    report_path = output_dir / "dataset_readiness_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\nWORLDWIDE DATASET AUDIT COMPLETED")
    print(f"Records: {len(df)}")
    print(f"Unique locations: {location_counts}")
    print(f"Categories: {category_counts}")
    print(f"Missing either coordinate: {missing_either}")
    print(f"Repeated-coordinate groups: {len(coordinate_groups)}")
    print(f"Duplicate filenames: {len(duplicate_filenames)}")
    print(f"\nOutputs saved in: {output_dir}")
    print(" - mineral_distribution.csv")
    print(" - geographical_distribution.csv")
    print(" - instrument_distribution.csv")
    print(" - condition_distribution.csv")
    print(" - geographical_data_gaps.csv")
    print(" - repeated_coordinate_groups.csv")
    print(" - duplicate_filenames.csv")
    print(" - dataset_readiness_report.txt")


if __name__ == "__main__":
    main()
