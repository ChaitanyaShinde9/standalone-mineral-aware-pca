
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Lab spectra"
    / "Raw spectra"
    / "TA"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "bajoca_lab_reflectance_scaling"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_MIN_WAVELENGTH = 300
EXPECTED_MAX_WAVELENGTH = 2600

THRESHOLDS = [1, 2, 10, 50]

REGIONS = {
    "Visible": (350, 700),
    "NIR": (700, 1300),
    "SWIR_1": (1300, 1800),
    "SWIR_2": (1800, 2000),
    "SWIR_3": (2000, 2500),
}


# ============================================================
# READ SPECTRAL FILE
# ============================================================

def read_spectrum(file_path):
    """
    Reads the first two numeric columns:
        Column 1 = wavelength
        Column 2 = reflectance/value

    Does not perform any scaling or normalization.
    """

    wavelengths = []
    reflectance = []
    headers = []
    numeric_rows = 0
    skipped_numeric_rows = 0

    number_pattern = (
        r"[-+]?(?:\d+\.\d*|\.\d+|\d+)"
        r"(?:[Ee][-+]?\d+)?"
    )

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:
            stripped = line.strip()

            if not stripped:
                continue

            numbers = re.findall(number_pattern, stripped)

            if len(numbers) >= 2:
                try:
                    wavelength = float(numbers[0])
                    value = float(numbers[1])

                    # Keep rows with plausible wavelength values.
                    if (
                        EXPECTED_MIN_WAVELENGTH
                        <= wavelength
                        <= EXPECTED_MAX_WAVELENGTH
                    ):
                        wavelengths.append(wavelength)
                        reflectance.append(value)
                        numeric_rows += 1
                    else:
                        skipped_numeric_rows += 1

                except ValueError:
                    skipped_numeric_rows += 1

            else:
                # Retain header lines for format investigation.
                if len(headers) < 30:
                    headers.append(stripped)

    if not wavelengths:
        raise ValueError("No valid wavelength/value rows found.")

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    valid = (
        np.isfinite(wavelengths)
        & np.isfinite(reflectance)
    )

    wavelengths = wavelengths[valid]
    reflectance = reflectance[valid]

    if len(wavelengths) == 0:
        raise ValueError("No finite spectral measurements found.")

    return {
        "wavelengths": wavelengths,
        "reflectance": reflectance,
        "headers": headers,
        "numeric_rows": numeric_rows,
        "skipped_numeric_rows": skipped_numeric_rows,
    }


# ============================================================
# ANALYZE ONE FILE
# ============================================================

def analyze_file(file_path):

    data = read_spectrum(file_path)

    wl = data["wavelengths"]
    values = data["reflectance"]

    result = {
        "filename": file_path.name,
        "full_path": str(file_path),
        "bands": len(values),
        "wavelength_min": float(np.min(wl)),
        "wavelength_max": float(np.max(wl)),
        "value_min": float(np.min(values)),
        "value_max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "numeric_rows": data["numeric_rows"],
        "skipped_numeric_rows": data["skipped_numeric_rows"],
    }

    for threshold in THRESHOLDS:
        result[f"count_above_{threshold}"] = int(
            np.sum(values > threshold)
        )

    # Per-region statistics
    for region_name, (low, high) in REGIONS.items():

        mask = (wl >= low) & (wl < high)
        region_values = values[mask]

        result[f"{region_name}_bands"] = len(region_values)

        if len(region_values) > 0:
            result[f"{region_name}_mean"] = float(
                np.mean(region_values)
            )
            result[f"{region_name}_max"] = float(
                np.max(region_values)
            )
            result[f"{region_name}_above_1"] = int(
                np.sum(region_values > 1)
            )
            result[f"{region_name}_above_10"] = int(
                np.sum(region_values > 10)
            )
        else:
            result[f"{region_name}_mean"] = np.nan
            result[f"{region_name}_max"] = np.nan
            result[f"{region_name}_above_1"] = 0
            result[f"{region_name}_above_10"] = 0

    return result, data


# ============================================================
# MAIN INVESTIGATION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("BAJOCA LAB REFLECTANCE SCALING INVESTIGATION")
    print("=" * 65)

    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"\nLaboratory data folder not found:\n{DATA_ROOT}"
        )

    files = sorted(DATA_ROOT.rglob("*.txt"))

    print(f"\nData folder: {DATA_ROOT}")
    print(f"Laboratory files found: {len(files)}")

    if not files:
        print("\nNo .txt files found.")
        return

    file_results = []
    wavelength_records = []
    saved_data = {}
    errors = []

    # --------------------------------------------------------
    # Process files
    # --------------------------------------------------------

    for index, file_path in enumerate(files, start=1):

        try:
            result, data = analyze_file(file_path)

            file_results.append(result)
            saved_data[str(file_path)] = data

            wl = data["wavelengths"]
            values = data["reflectance"]

            for wavelength, value in zip(wl, values):
                wavelength_records.append({
                    "filename": file_path.name,
                    "wavelength": wavelength,
                    "value": value,
                })

        except Exception as error:
            errors.append({
                "filename": file_path.name,
                "error": str(error),
            })

        if index % 10 == 0 or index == len(files):
            print(f"Processed {index}/{len(files)} files")

    if not file_results:
        print("\nNo files could be analyzed.")
        return

    # --------------------------------------------------------
    # DataFrames
    # --------------------------------------------------------

    summary_df = pd.DataFrame(file_results)

    wavelength_df = pd.DataFrame(wavelength_records)

    errors_df = pd.DataFrame(errors)

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    summary_path = OUTPUT_ROOT / "lab_file_scaling_summary.csv"
    wavelength_path = OUTPUT_ROOT / "lab_wavelength_scaling_summary.csv"
    errors_path = OUTPUT_ROOT / "lab_scaling_errors.csv"

    summary_df.to_csv(summary_path, index=False)

    # Wavelength-level aggregation
    wavelength_summary = (
        wavelength_df.groupby("wavelength")
        .agg(
            measurements=("value", "count"),
            median_value=("value", "median"),
            mean_value=("value", "mean"),
            maximum_value=("value", "max"),
            measurements_above_1=("value", lambda x: (x > 1).sum()),
            measurements_above_10=("value", lambda x: (x > 10).sum()),
            measurements_above_50=("value", lambda x: (x > 50).sum()),
        )
        .reset_index()
    )

    wavelength_summary["percent_above_1"] = (
        wavelength_summary["measurements_above_1"]
        / wavelength_summary["measurements"]
        * 100
    )

    wavelength_summary.to_csv(wavelength_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    # --------------------------------------------------------
    # Overall report
    # --------------------------------------------------------

    all_values = wavelength_df["value"].to_numpy()

    print("\n" + "=" * 65)
    print("OVERALL LABORATORY DATA REPORT")
    print("=" * 65)

    print(f"\nFiles discovered: {len(files)}")
    print(f"Successfully analyzed: {len(summary_df)}")
    print(f"Processing errors: {len(errors_df)}")

    print(f"\nTotal measurements: {len(all_values)}")

    print("\nREFLECTANCE/VALUE DISTRIBUTION")
    print("-" * 45)

    print(f"Minimum: {np.min(all_values):.6f}")
    print(f"Maximum: {np.max(all_values):.6f}")
    print(f"Mean: {np.mean(all_values):.6f}")
    print(f"Median: {np.median(all_values):.6f}")
    print(f"90th percentile: {np.percentile(all_values, 90):.6f}")
    print(f"95th percentile: {np.percentile(all_values, 95):.6f}")
    print(f"99th percentile: {np.percentile(all_values, 99):.6f}")

    print("\nTHRESHOLD INVESTIGATION")
    print("-" * 45)

    for threshold in THRESHOLDS:

        count = int(np.sum(all_values > threshold))
        percentage = count / len(all_values) * 100

        files_count = int(
            (summary_df[f"count_above_{threshold}"] > 0).sum()
        )

        print(
            f"Values > {threshold:>2}: "
            f"{count:>7} measurements "
            f"({percentage:6.2f}%) | "
            f"{files_count} files"
        )

    # --------------------------------------------------------
    # Spectral region report
    # --------------------------------------------------------

    print("\nSPECTRAL REGION INVESTIGATION")
    print("-" * 65)

    for region_name, (low, high) in REGIONS.items():

        region = wavelength_df[
            (wavelength_df["wavelength"] >= low)
            & (wavelength_df["wavelength"] < high)
        ]["value"].to_numpy()

        if len(region) == 0:
            continue

        print(f"\n{region_name} ({low}-{high} nm)")
        print(f"Measurements: {len(region)}")
        print(f"Mean: {np.mean(region):.6f}")
        print(f"Median: {np.median(region):.6f}")
        print(f"Maximum: {np.max(region):.6f}")
        print(f"Values > 1: {np.sum(region > 1)}")
        print(f"Values > 10: {np.sum(region > 10)}")
        print(f"Values > 50: {np.sum(region > 50)}")

    # --------------------------------------------------------
    # Top extreme files
    # --------------------------------------------------------

    print("\nTOP 10 FILES BY MAXIMUM VALUE")
    print("-" * 65)

    top_files = summary_df.sort_values(
        "value_max",
        ascending=False
    ).head(10)

    columns = [
        "filename",
        "bands",
        "value_max",
        "median",
        "p99",
        "count_above_1",
        "count_above_10",
        "count_above_50",
    ]

    print(
        top_files[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # Wavelengths with extreme values
    # --------------------------------------------------------

    print("\nTOP 15 WAVELENGTHS BY FREQUENCY OF VALUES ABOVE 1")
    print("-" * 65)

    top_wavelengths = wavelength_summary.sort_values(
        ["percent_above_1", "maximum_value"],
        ascending=False
    ).head(15)

    print(
        top_wavelengths[
            [
                "wavelength",
                "measurements",
                "measurements_above_1",
                "percent_above_1",
                "median_value",
                "maximum_value",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # Raw header inspection
    # --------------------------------------------------------

    print("\nRAW HEADER INSPECTION")
    print("=" * 65)

    # Five most extreme files
    extreme_paths = top_files["full_path"].tolist()

    # Also inspect two files with the smallest maximum values
    normal_files = summary_df.sort_values(
        "value_max",
        ascending=True
    ).head(2)["full_path"].tolist()

    selected_paths = extreme_paths[:5] + normal_files

    for path_string in selected_paths:

        path = Path(path_string)
        data = saved_data.get(path_string)

        if data is None:
            continue

        print(f"\nFILE: {path.name}")

        print("Header lines:")

        if data["headers"]:
            for header in data["headers"][:15]:
                print(f"  {header}")
        else:
            print("  No non-numeric header lines captured.")

        values = data["reflectance"]

        print(
            "First 5 parsed values:",
            np.round(values[:5], 6).tolist()
        )

        print(
            "Last 5 parsed values:",
            np.round(values[-5:], 6).tolist()
        )

    # --------------------------------------------------------
    # Final notes
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INVESTIGATION COMPLETE")
    print("=" * 65)

    print("\nOUTPUT FILES:")
    print(f"1. {summary_path}")
    print(f"2. {wavelength_path}")
    print(f"3. {errors_path}")

    print("\nIMPORTANT:")
    print("- Original spectra were not modified.")
    print("- No division by 100 was performed.")
    print("- No clipping or normalization was performed.")
    print("- The first two numeric columns were interpreted as")
    print("  wavelength and measurement value.")
    print("- Confirm this column interpretation from the raw headers")
    print("  before deciding on any scaling conversion.")

    print("\nNEXT STEP:")
    print("Use the RAW HEADER INSPECTION section to check the")
    print("measurement units and file formats of extreme samples.")


if __name__ == "__main__":
    main()
