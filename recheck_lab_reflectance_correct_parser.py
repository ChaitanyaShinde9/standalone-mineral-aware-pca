
from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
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
    / "lab_reflectance_correct_parser"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

FILE_SUMMARY = OUTPUT_ROOT / "corrected_lab_file_summary.csv"
WAVELENGTH_SUMMARY = OUTPUT_ROOT / "corrected_lab_wavelength_summary.csv"
ERROR_REPORT = OUTPUT_ROOT / "corrected_lab_parsing_errors.csv"

THRESHOLDS = [1, 2, 10, 50]

REGIONS = {
    "Visible": (350, 700),
    "NIR": (700, 1300),
    "SWIR_1": (1300, 1800),
    "SWIR_2": (1800, 2000),
    "SWIR_3": (2000, 2501),
}


# ============================================================
# FILE DISCOVERY
# ============================================================

def discover_files():
    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Data folder not found:\n{DATA_ROOT}"
        )

    files = [
        p for p in DATA_ROOT.rglob("*")
        if p.is_file()
        and p.name.lower().endswith(".txt")
        and (
            ".sr." in p.name.lower()
            or ".asd." in p.name.lower()
        )
    ]

    return sorted(files)


# ============================================================
# FILE TYPE
# ============================================================

def identify_file_type(path):
    name = path.name.lower()

    if ".sr." in name:
        return "SR-6500"

    if ".asd." in name:
        return "ASD"

    return "Unknown"


# ============================================================
# NUMERIC LINE PARSER
# ============================================================

def parse_numeric_line(line):
    """
    Extract numeric values from a line.

    Expected spectral data format:
        wavelength    measurement

    Examples:
        350            0.138122
        2481.0         22.9282

    Header lines and non-numeric lines are ignored.
    """

    parts = re.split(r"[\s,;]+", line.strip())

    if len(parts) < 2:
        return None

    try:
        wavelength = float(parts[0])
        measurement = float(parts[1])
    except (ValueError, TypeError):
        return None

    if not np.isfinite(wavelength):
        return None

    if not np.isfinite(measurement):
        return None

    # Keep only plausible spectral wavelengths.
    if not 300 <= wavelength <= 2600:
        return None

    return wavelength, measurement


# ============================================================
# READ ONE SPECTRUM
# ============================================================

def read_spectrum(path):
    wavelengths = []
    measurements = []
    header_lines = []

    data_marker_found = False

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:

            stripped = line.strip()

            if not stripped:
                continue

            # SR-6500 files have a Data: marker.
            if stripped.lower() == "data:":
                data_marker_found = True
                continue

            # Preserve non-numeric header information.
            parsed = parse_numeric_line(stripped)

            if parsed is None:
                if not data_marker_found and len(header_lines) < 35:
                    header_lines.append(stripped)
                continue

            wavelength, measurement = parsed

            wavelengths.append(wavelength)
            measurements.append(measurement)

    if not wavelengths:
        raise ValueError("No valid wavelength/measurement rows found.")

    wavelengths = np.asarray(wavelengths, dtype=float)
    measurements = np.asarray(measurements, dtype=float)

    if len(wavelengths) != len(measurements):
        raise ValueError("Wavelength and measurement counts differ.")

    # Sort both arrays together if the source is not ordered.
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    measurements = measurements[order]

    return wavelengths, measurements, header_lines


# ============================================================
# BASIC STATISTICS
# ============================================================

def calculate_statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {}

    result = {
        "count": len(values),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }

    for threshold in THRESHOLDS:
        result[f"count_above_{threshold}"] = int(
            np.sum(values > threshold)
        )

    return result


# ============================================================
# REGION STATISTICS
# ============================================================

def calculate_region_statistics(wavelengths, values):
    results = {}

    for region_name, (low, high) in REGIONS.items():

        mask = (
            (wavelengths >= low)
            & (wavelengths < high)
        )

        region_values = values[mask]

        if len(region_values) == 0:
            continue

        stats = calculate_statistics(region_values)

        results[region_name] = stats

    return results


# ============================================================
# MAIN INVESTIGATION
# ============================================================

def main():

    print("\n" + "=" * 68)
    print("CORRECTED LAB REFLECTANCE PARSING INVESTIGATION")
    print("=" * 68)

    print(f"\nData folder:\n{DATA_ROOT}")

    files = discover_files()

    if not files:
        print("\nNo SR-6500 or ASD .txt files found.")
        return

    print(f"\nLaboratory files discovered: {len(files)}")

    file_records = []
    wavelength_records = []
    error_records = []

    all_values = {
        "SR-6500": [],
        "ASD": [],
    }

    all_region_values = {
        file_type: {region: [] for region in REGIONS}
        for file_type in all_values
    }

    type_file_counts = {
        "SR-6500": 0,
        "ASD": 0,
    }

    type_processed_counts = {
        "SR-6500": 0,
        "ASD": 0,
    }

    # --------------------------------------------------------
    # PROCESS FILES
    # --------------------------------------------------------

    for index, path in enumerate(files, start=1):

        file_type = identify_file_type(path)
        type_file_counts[file_type] = (
            type_file_counts.get(file_type, 0) + 1
        )

        try:
            wavelengths, values, headers = read_spectrum(path)

            if file_type not in all_values:
                all_values[file_type] = []
                all_region_values[file_type] = {
                    region: [] for region in REGIONS
                }

            type_processed_counts[file_type] = (
                type_processed_counts.get(file_type, 0) + 1
            )

            stats = calculate_statistics(values)

            differences = np.diff(wavelengths)

            unique_wavelengths = len(np.unique(wavelengths))

            record = {
                "filename": path.name,
                "file_type": file_type,
                "full_path": str(path),
                "bands": len(values),
                "unique_wavelengths": unique_wavelengths,
                "wavelength_min": float(np.min(wavelengths)),
                "wavelength_max": float(np.max(wavelengths)),
                "wavelength_strictly_increasing": bool(
                    np.all(differences > 0)
                ),
                "measurement_min": stats["minimum"],
                "measurement_max": stats["maximum"],
                "measurement_mean": stats["mean"],
                "measurement_median": stats["median"],
                "measurement_std": stats["std"],
                "p90": stats["p90"],
                "p95": stats["p95"],
                "p99": stats["p99"],
            }

            for threshold in THRESHOLDS:
                count = stats[f"count_above_{threshold}"]

                record[f"count_above_{threshold}"] = count
                record[f"percent_above_{threshold}"] = (
                    100 * count / len(values)
                )

            file_records.append(record)

            all_values[file_type].extend(values.tolist())

            # Store wavelength-level observations.
            for wavelength, measurement in zip(wavelengths, values):
                wavelength_records.append({
                    "file_type": file_type,
                    "wavelength": wavelength,
                    "measurement": measurement,
                })

            # Store region-level measurements.
            region_stats = calculate_region_statistics(
                wavelengths, values
            )

            for region_name, region_stat in region_stats.items():
                mask = (
                    (wavelengths >= REGIONS[region_name][0])
                    & (wavelengths < REGIONS[region_name][1])
                )

                all_region_values[file_type][region_name].extend(
                    values[mask].tolist()
                )

        except Exception as exc:

            error_records.append({
                "filename": path.name,
                "file_type": file_type,
                "error": str(exc),
            })

        if index % 10 == 0 or index == len(files):
            print(
                f"Processed {index}/{len(files)} files"
            )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    file_df = pd.DataFrame(file_records)
    wavelength_df = pd.DataFrame(wavelength_records)
    error_df = pd.DataFrame(error_records)

    file_df.to_csv(FILE_SUMMARY, index=False)
    error_df.to_csv(ERROR_REPORT, index=False)

    if not wavelength_df.empty:

        wavelength_summary = (
            wavelength_df
            .groupby(["file_type", "wavelength"])
            .agg(
                measurements=("measurement", "count"),
                mean_value=("measurement", "mean"),
                median_value=("measurement", "median"),
                maximum_value=("measurement", "max"),
                minimum_value=("measurement", "min"),
                measurements_above_1=(
                    "measurement",
                    lambda x: int((x > 1).sum())
                ),
                measurements_above_10=(
                    "measurement",
                    lambda x: int((x > 10).sum())
                ),
            )
            .reset_index()
        )

        wavelength_summary["percent_above_1"] = (
            100
            * wavelength_summary["measurements_above_1"]
            / wavelength_summary["measurements"]
        )

        wavelength_summary.to_csv(
            WAVELENGTH_SUMMARY,
            index=False
        )

    # --------------------------------------------------------
    # OVERALL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("OVERALL CORRECTED DATA REPORT")
    print("=" * 68)

    print(f"\nFiles discovered: {len(files)}")
    print(f"Successfully analyzed: {len(file_records)}")
    print(f"Processing errors: {len(error_records)}")

    for file_type in ["SR-6500", "ASD"]:

        values = np.asarray(
            all_values.get(file_type, []),
            dtype=float
        )

        print("\n" + "-" * 68)
        print(f"{file_type} RESULTS")
        print("-" * 68)

        print(
            f"Files found: {type_file_counts.get(file_type, 0)}"
        )

        print(
            f"Files processed: {type_processed_counts.get(file_type, 0)}"
        )

        if len(values) == 0:
            print("No valid measurements.")
            continue

        stats = calculate_statistics(values)

        print(f"Measurements: {stats['count']}")
        print(f"Minimum: {stats['minimum']:.6f}")
        print(f"Maximum: {stats['maximum']:.6f}")
        print(f"Mean: {stats['mean']:.6f}")
        print(f"Median: {stats['median']:.6f}")
        print(f"Standard deviation: {stats['std']:.6f}")
        print(f"90th percentile: {stats['p90']:.6f}")
        print(f"95th percentile: {stats['p95']:.6f}")
        print(f"99th percentile: {stats['p99']:.6f}")

        print("\nTHRESHOLD INVESTIGATION")

        for threshold in THRESHOLDS:

            count = stats[f"count_above_{threshold}"]
            percentage = 100 * count / len(values)

            print(
                f"Values > {threshold:>2}: "
                f"{count:>10} "
                f"({percentage:6.2f}%)"
            )

        # ----------------------------------------------------
        # REGION REPORT
        # ----------------------------------------------------

        print("\nSPECTRAL REGION INVESTIGATION")

        for region_name in REGIONS:

            region_values = np.asarray(
                all_region_values[file_type][region_name],
                dtype=float
            )

            if len(region_values) == 0:
                continue

            region_stats = calculate_statistics(region_values)

            print(f"\n{region_name} ({REGIONS[region_name][0]}-"
                  f"{REGIONS[region_name][1]} nm)")

            print(f"Measurements: {region_stats['count']}")
            print(f"Mean: {region_stats['mean']:.6f}")
            print(f"Median: {region_stats['median']:.6f}")
            print(f"Maximum: {region_stats['maximum']:.6f}")

            for threshold in [1, 10, 50]:
                print(
                    f"Values > {threshold}: "
                    f"{region_stats[f'count_above_{threshold}']}"
                )

    # --------------------------------------------------------
    # TOP 10 FILES
    # --------------------------------------------------------

    if not file_df.empty:

        print("\n" + "=" * 68)
        print("TOP 10 FILES BY MAXIMUM MEASUREMENT")
        print("=" * 68)

        columns = [
            "filename",
            "file_type",
            "bands",
            "measurement_min",
            "measurement_max",
            "measurement_median",
            "p99",
            "count_above_1",
            "count_above_10",
            "count_above_50",
        ]

        print(
            file_df.nlargest(10, "measurement_max")[columns]
            .to_string(index=False)
        )

        # ----------------------------------------------------
        # FILE TYPE COMPARISON
        # ----------------------------------------------------

        print("\n" + "=" * 68)
        print("FILE TYPE COMPARISON")
        print("=" * 68)

        comparison = (
            file_df.groupby("file_type")
            .agg(
                files=("filename", "count"),
                average_median=("measurement_median", "mean"),
                average_maximum=("measurement_max", "mean"),
                average_p99=("p99", "mean"),
                files_with_values_above_1=(
                    "count_above_1",
                    lambda x: int((x > 0).sum())
                ),
                files_with_values_above_10=(
                    "count_above_10",
                    lambda x: int((x > 0).sum())
                ),
            )
        )

        print(comparison.to_string())

    # --------------------------------------------------------
    # WAVELENGTH CHECK
    # --------------------------------------------------------

    if not wavelength_df.empty:

        print("\n" + "=" * 68)
        print("TOP WAVELENGTHS BY FREQUENCY OF VALUES ABOVE 1")
        print("=" * 68)

        for file_type in ["SR-6500", "ASD"]:

            subset = wavelength_df[
                wavelength_df["file_type"] == file_type
            ]

            if subset.empty:
                continue

            summary = (
                subset.groupby("wavelength")
                .agg(
                    measurements=("measurement", "count"),
                    above_1=(
                        "measurement",
                        lambda x: int((x > 1).sum())
                    ),
                    median_value=("measurement", "median"),
                    maximum_value=("measurement", "max"),
                )
                .reset_index()
            )

            summary["percent_above_1"] = (
                100 * summary["above_1"] / summary["measurements"]
            )

            print(f"\n{file_type}")

            print(
                summary.nlargest(10, "percent_above_1")
                .to_string(index=False)
            )

    # --------------------------------------------------------
    # QUALITY CHECK
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("PARSING QUALITY CHECK")
    print("=" * 68)

    if not file_df.empty:

        print(
            "Files with 2151 bands:",
            int((file_df["bands"] == 2151).sum())
        )

        print(
            "Files with unexpected band count:",
            int((file_df["bands"] != 2151).sum())
        )

        print(
            "Files with duplicate wavelengths:",
            int(
                (
                    file_df["unique_wavelengths"]
                    != file_df["bands"]
                ).sum()
            )
        )

        print(
            "Files with non-increasing wavelength order:",
            int(
                (~file_df["wavelength_strictly_increasing"]).sum()
            )
        )

    print("\nOriginal spectra were not modified.")
    print("No division by 100 was performed.")
    print("No clipping or normalization was performed.")
    print("Wavelength column was excluded from measurement statistics.")

    print("\n" + "=" * 68)
    print("INVESTIGATION COMPLETE")
    print("=" * 68)

    print("\nOUTPUT FILES:")
    print(f"1. {FILE_SUMMARY}")
    print(f"2. {WAVELENGTH_SUMMARY}")
    print(f"3. {ERROR_REPORT}")


if __name__ == "__main__":
    main()
