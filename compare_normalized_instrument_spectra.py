
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "normalized_lab_spectra"
    / "TA"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "instrument_comparison"
)

PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_BANDS = 2151
EXPECTED_MIN_WAVELENGTH = 350
EXPECTED_MAX_WAVELENGTH = 2500

# Wavelength regions used for comparison.
REGIONS = {
    "Visible": (350, 700),
    "NIR": (700, 1300),
    "SWIR-1": (1300, 1800),
    "SWIR-2": (1800, 2100),
    "SWIR-3": (2100, 2501),
}


# ============================================================
# HELPERS
# ============================================================

def extract_numbers(line):
    """
    Extract numeric values from a line.
    Supports whitespace, tab and comma-separated data.
    """
    parts = re.split(r"[\s,;]+", line.strip())

    values = []

    for part in parts:
        if not part:
            continue

        try:
            value = float(part)
            if np.isfinite(value):
                values.append(value)
        except ValueError:
            continue

    return values


def identify_instrument(file_path, lines):
    """
    Identify instrument using the file header and filename.
    """

    header = " ".join(lines[:50]).lower()
    filename = file_path.name.lower()

    # Explicit header identification first.
    if "sr-6500" in header or "sr6500" in header:
        return "SR-6500"

    if re.search(r"\basd\b", header):
        return "ASD"

    # Filename-based fallback.
    if ".sr." in filename or filename.endswith(".sr.txt"):
        return "SR-6500"

    if ".asd." in filename or filename.endswith(".asd.txt"):
        return "ASD"

    return "Unknown"



def read_spectrum(file_path):
    """
    Read wavelength and reflectance columns.

    Start reading only after the actual wavelength column heading,
    preventing numeric metadata in the header from being counted.
    """

    lines = file_path.read_text(
        encoding="utf-8",
        errors="ignore"
    ).splitlines()

    wavelengths = []
    reflectance = []

    header_index = None

    # Find the actual spectral column heading.
    for i, line in enumerate(lines):

        lower = line.lower()

        if re.search(r"\bwvl\b", lower) or "wavelength" in lower:
            header_index = i
            break

    if header_index is None:
        raise ValueError(
            "Could not find Wvl/Wavelength column heading."
        )

    # Read only rows after the column heading.
    for line in lines[header_index + 1:]:

        values = extract_numbers(line)

        if len(values) < 2:
            continue

        wavelength = values[0]
        value = values[1]

        if (
            EXPECTED_MIN_WAVELENGTH <= wavelength
            <= EXPECTED_MAX_WAVELENGTH
        ):
            wavelengths.append(wavelength)
            reflectance.append(value)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:
        raise ValueError("No valid spectral data rows found.")

    # Sort by wavelength.
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    if len(wavelengths) != EXPECTED_BANDS:
        raise ValueError(
            f"Expected {EXPECTED_BANDS} bands, "
            f"found {len(wavelengths)}."
        )

    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError(
            "Duplicate or non-increasing wavelengths."
        )

    if not np.all(np.isfinite(reflectance)):
        raise ValueError("Non-finite reflectance values found.")

    if np.any(reflectance < 0) or np.any(reflectance > 1):
        raise ValueError(
            "Reflectance outside normalized range [0, 1]."
        )

    instrument = identify_instrument(file_path, lines)

    return wavelengths, reflectance, instrument


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    files = sorted(DATA_DIR.glob("*"))

    records = []
    errors = []

    reference_wavelengths = None

    for file_path in files:

        if not file_path.is_file():
            continue

        try:
            wavelengths, reflectance, instrument = read_spectrum(
                file_path
            )

            if instrument == "Unknown":
                errors.append(
                    (file_path.name, "Instrument not identified")
                )
                continue

            if reference_wavelengths is None:
                reference_wavelengths = wavelengths.copy()

            elif not np.allclose(
                wavelengths,
                reference_wavelengths,
                atol=0.001
            ):
                errors.append(
                    (file_path.name, "Wavelength grid mismatch")
                )
                continue

            records.append({
                "filename": file_path.name,
                "instrument": instrument,
                "wavelengths": wavelengths,
                "reflectance": reflectance
            })

        except Exception as exc:
            errors.append((file_path.name, str(exc)))

    return records, errors, reference_wavelengths


# ============================================================
# STATISTICS
# ============================================================

def calculate_instrument_summary(records):

    rows = []

    for instrument in ["SR-6500", "ASD"]:

        selected = [
            r for r in records
            if r["instrument"] == instrument
        ]

        if not selected:
            continue

        matrix = np.vstack([
            r["reflectance"] for r in selected
        ])

        values = matrix.flatten()

        rows.append({
            "instrument": instrument,
            "file_count": len(selected),
            "measurement_count": len(values),
            "mean_reflectance": np.mean(values),
            "median_reflectance": np.median(values),
            "std_reflectance": np.std(values),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "p05": np.percentile(values, 5),
            "p95": np.percentile(values, 95),
        })

    return pd.DataFrame(rows)


def calculate_region_summary(records):

    rows = []

    for instrument in ["SR-6500", "ASD"]:

        selected = [
            r for r in records
            if r["instrument"] == instrument
        ]

        if not selected:
            continue

        matrix = np.vstack([
            r["reflectance"] for r in selected
        ])

        wavelengths = selected[0]["wavelengths"]

        for region, (lower, upper) in REGIONS.items():

            mask = (
                (wavelengths >= lower)
                & (wavelengths < upper)
            )

            region_values = matrix[:, mask].flatten()

            rows.append({
                "instrument": instrument,
                "region": region,
                "wavelength_start_nm": lower,
                "wavelength_end_nm": upper,
                "mean_reflectance": np.mean(region_values),
                "median_reflectance": np.median(region_values),
                "std_reflectance": np.std(region_values),
                "minimum": np.min(region_values),
                "maximum": np.max(region_values),
            })

    return pd.DataFrame(rows)


def calculate_wavelength_comparison(records, wavelengths):

    rows = []

    instrument_matrices = {}

    for instrument in ["SR-6500", "ASD"]:

        selected = [
            r for r in records
            if r["instrument"] == instrument
        ]

        if selected:
            instrument_matrices[instrument] = np.vstack([
                r["reflectance"] for r in selected
            ])

    if "SR-6500" not in instrument_matrices or \
       "ASD" not in instrument_matrices:

        return pd.DataFrame(), None

    sr_matrix = instrument_matrices["SR-6500"]
    asd_matrix = instrument_matrices["ASD"]

    sr_mean = np.mean(sr_matrix, axis=0)
    asd_mean = np.mean(asd_matrix, axis=0)

    sr_std = np.std(sr_matrix, axis=0)
    asd_std = np.std(asd_matrix, axis=0)

    difference = sr_mean - asd_mean

    for i, wavelength in enumerate(wavelengths):

        rows.append({
            "wavelength_nm": wavelength,
            "sr6500_mean": sr_mean[i],
            "asd_mean": asd_mean[i],
            "sr6500_std": sr_std[i],
            "asd_std": asd_std[i],
            "mean_difference_sr_minus_asd": difference[i],
            "absolute_mean_difference": abs(difference[i]),
        })

    comparison = pd.DataFrame(rows)

    curve_data = {
        "sr_mean": sr_mean,
        "asd_mean": asd_mean,
        "sr_std": sr_std,
        "asd_std": asd_std,
        "difference": difference,
        "sr_matrix": sr_matrix,
        "asd_matrix": asd_matrix,
    }

    return comparison, curve_data


# ============================================================
# PLOTS
# ============================================================

def create_plots(wavelengths, curve_data, region_summary):

    if curve_data is None:
        print(
            "\nWARNING: Both instruments are not available. "
            "Instrument comparison plots skipped."
        )
        return

    sr_mean = curve_data["sr_mean"]
    asd_mean = curve_data["asd_mean"]

    sr_std = curve_data["sr_std"]
    asd_std = curve_data["asd_std"]

    difference = curve_data["difference"]

    # --------------------------------------------------------
    # 1. Mean spectral curves
    # --------------------------------------------------------

    plt.figure(figsize=(13, 6))

    plt.plot(
        wavelengths,
        sr_mean,
        label="SR-6500 mean",
        linewidth=1.5
    )

    plt.plot(
        wavelengths,
        asd_mean,
        label="ASD mean",
        linewidth=1.5
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Normalized Reflectance")
    plt.title("Mean Spectral Curve: SR-6500 vs ASD")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "mean_spectral_comparison.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # 2. Mean curves with standard deviation
    # --------------------------------------------------------

    plt.figure(figsize=(13, 6))

    plt.plot(wavelengths, sr_mean, label="SR-6500")
    plt.fill_between(
        wavelengths,
        sr_mean - sr_std,
        sr_mean + sr_std,
        alpha=0.2
    )

    plt.plot(wavelengths, asd_mean, label="ASD")
    plt.fill_between(
        wavelengths,
        asd_mean - asd_std,
        asd_mean + asd_std,
        alpha=0.2
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Normalized Reflectance")
    plt.title("Mean Spectra with Standard Deviation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "spectral_variability_comparison.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # 3. Difference between mean curves
    # --------------------------------------------------------

    plt.figure(figsize=(13, 5))

    plt.plot(
        wavelengths,
        difference,
        linewidth=1
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("SR-6500 Mean - ASD Mean")
    plt.title("Wavelength-wise Mean Reflectance Difference")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "wavelength_mean_difference.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # 4. Region-wise mean comparison
    # --------------------------------------------------------

    pivot = region_summary.pivot(
        index="region",
        columns="instrument",
        values="mean_reflectance"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_xlabel("Spectral Region")
    ax.set_ylabel("Mean Normalized Reflectance")
    ax.set_title("Region-wise Instrument Comparison")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "region_mean_comparison.png",
        dpi=300
    )
    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("NORMALIZED INSTRUMENT COMPARISON")
    print("=" * 65)

    print(f"\nInput directory:\n{DATA_DIR}")

    if not DATA_DIR.exists():
        print("\nERROR: Normalized data directory not found.")
        return

    records, errors, wavelengths = load_dataset()

    sr_count = sum(
        r["instrument"] == "SR-6500" for r in records
    )

    asd_count = sum(
        r["instrument"] == "ASD" for r in records
    )

    print("\nDATA LOADING SUMMARY")
    print("-" * 65)

    print(f"Successfully loaded files : {len(records)}")
    print(f"SR-6500 files             : {sr_count}")
    print(f"ASD files                 : {asd_count}")
    print(f"Unknown/failed files      : {len(errors)}")

    if not records:
        print("\nERROR: No usable spectra were loaded.")
        return

    if errors:
        error_df = pd.DataFrame(
            errors,
            columns=["filename", "error"]
        )

        error_path = OUTPUT_DIR / "loading_errors.csv"
        error_df.to_csv(error_path, index=False)

        print("\nLoading errors saved:", error_path)

        for filename, error in errors[:5]:
            print(f"  {filename}: {error}")

    if sr_count == 0 or asd_count == 0:
        print(
            "\nERROR: Both SR-6500 and ASD spectra are required "
            "for comparison."
        )
        return

    # --------------------------------------------------------
    # Overall statistics
    # --------------------------------------------------------

    summary = calculate_instrument_summary(records)

    summary_path = OUTPUT_DIR / "instrument_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nOVERALL INSTRUMENT STATISTICS")
    print("-" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Region statistics
    # --------------------------------------------------------

    region_summary = calculate_region_summary(records)

    region_path = OUTPUT_DIR / "region_summary.csv"
    region_summary.to_csv(region_path, index=False)

    print("\nREGION-WISE MEAN REFLECTANCE")
    print("-" * 65)

    print(
        region_summary[
            ["instrument", "region", "mean_reflectance", "std_reflectance"]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Wavelength-wise comparison
    # --------------------------------------------------------

    wavelength_comparison, curve_data = (
        calculate_wavelength_comparison(records, wavelengths)
    )

    if not wavelength_comparison.empty:

        wavelength_path = (
            OUTPUT_DIR / "wavelength_comparison.csv"
        )

        wavelength_comparison.to_csv(
            wavelength_path,
            index=False
        )

        print("\nWAVELENGTH-WISE COMPARISON")
        print("-" * 65)

        print(
            "Average absolute difference:",
            f"{wavelength_comparison['absolute_mean_difference'].mean():.6f}"
        )

        print(
            "Maximum absolute difference:",
            f"{wavelength_comparison['absolute_mean_difference'].max():.6f}"
        )

        top_differences = wavelength_comparison.nlargest(
            10,
            "absolute_mean_difference"
        )

        print("\nTOP 10 WAVELENGTHS WITH LARGEST MEAN DIFFERENCE")

        print(
            top_differences[
                [
                    "wavelength_nm",
                    "sr6500_mean",
                    "asd_mean",
                    "absolute_mean_difference"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    create_plots(
        wavelengths,
        curve_data,
        region_summary
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)

    print(f"\nSpectra analyzed : {len(records)}")
    print(f"SR-6500          : {sr_count}")
    print(f"ASD              : {asd_count}")

    print("\nOUTPUT FILES")
    print("-" * 65)

    print("1. instrument_summary.csv")
    print("2. region_summary.csv")
    print("3. wavelength_comparison.csv")
    print("4. loading_errors.csv (only if errors occurred)")

    print("\nPLOTS")
    print("-" * 65)

    print("1. mean_spectral_comparison.png")
    print("2. spectral_variability_comparison.png")
    print("3. wavelength_mean_difference.png")
    print("4. region_mean_comparison.png")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nINTERPRETATION NOTE")
    print("-" * 65)
    print(
        "These are comparisons of instrument-specific sample "
        "distributions. Differences may reflect sample composition, "
        "measurement conditions, or instrument response. They do "
        "not independently establish instrument calibration bias."
    )


if __name__ == "__main__":
    main()
