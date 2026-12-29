
"""
AUDIT V3 INSTRUMENT NORMALIZATION

Purpose:
1. Audit ASD and SR-6500 reflectance normalization.
2. Check wavelength grids and spectral value ranges.
3. Compare reflectance distributions by instrument and category.
4. Identify extreme spectra and possible outliers.
5. Save CSV reports and diagnostic plots.

Important:
- ASD reflectance is already fractional.
- SR-6500 Reflect. % values are divided by 100.
- Original raw files are never modified.
- This script does not require location metadata.
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "v3_instrument_normalization_audit"
)

EXPECTED_COUNTS = {
    "L": {"ASD": 36, "SR-6500": 48},
    "TA": {"ASD": 64, "SR-6500": 132},
    "SC": {"ASD": 0, "SR-6500": 60},
}

EXPECTED_BANDS = 2151
EXPECTED_MIN_WAVELENGTH = 350
EXPECTED_MAX_WAVELENGTH = 2500

# Broad diagnostic threshold, not a physical validity rule.
HIGH_REFLECTANCE_WARNING = 1.0

# Wavelength regions in nm.
REGIONS = {
    "VIS": (350, 700),
    "NIR": (700, 1300),
    "SWIR1": (1300, 1800),
    "SWIR2": (1800, 2500),
}


# ============================================================
# SPECTRUM READER
# ============================================================

def read_spectrum(file_path):
    """
    Read ASD and SR-6500 spectral files.

    ASD:
        Wavelength <sample_name>
        Reflectance already fractional.

    SR-6500:
        Wvl Reflect. %
        Reflectance divided by 100.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:
        lines = f.readlines()

    header_index = None
    instrument = None
    conversion = "none"

    for i, line in enumerate(lines):
        low = line.strip().lower()

        # Actual SR-6500 measurement header.
        if re.match(
            r"^wvl\s+reflect(?:ance)?\.?\s*%",
            low
        ):
            header_index = i
            instrument = "SR-6500"
            conversion = "percent_to_fraction"
            break

        # Actual ASD measurement header.
        # Excludes metadata such as "Wavelength Range".
        if re.match(
            r"^wavelength\s+(?!range\b)[^\s:]+(?:\s|$)",
            low
        ):
            header_index = i
            instrument = "ASD"
            conversion = "none"
            break

    if header_index is None:
        raise ValueError("Spectral measurement header not found")

    wavelengths = []
    raw_values = []

    for line in lines[header_index + 1:]:
        parts = line.strip().replace(",", " ").split()

        if len(parts) < 2:
            continue

        try:
            wl = float(parts[0])
            value = float(parts[1])
        except ValueError:
            continue

        wavelengths.append(wl)
        raw_values.append(value)

    wavelength = np.asarray(wavelengths, dtype=float)
    raw_reflectance = np.asarray(raw_values, dtype=float)

    if len(wavelength) == 0:
        raise ValueError("No numerical spectral measurements")

    if len(wavelength) != len(raw_reflectance):
        raise ValueError("Wavelength/value length mismatch")

    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Non-finite wavelength values")

    if not np.all(np.isfinite(raw_reflectance)):
        raise ValueError("Non-finite reflectance values")

    # Apply instrument-specific conversion.
    if instrument == "SR-6500":
        reflectance = raw_reflectance / 100.0
    else:
        reflectance = raw_reflectance.copy()

    return (
        wavelength,
        raw_reflectance,
        reflectance,
        instrument,
        conversion
    )


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_stat(values, function):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.nan

    return float(function(values))


def get_region_mask(wavelength, start, end):
    return (wavelength >= start) & (wavelength < end)


def get_category(file_path):
    """
    Category is determined from the parent folder:
    L, TA or SC.
    """

    for parent in file_path.parents:
        if parent.name.upper() in {"L", "TA", "SC"}:
            return parent.name.upper()

    return "UNKNOWN"


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("=" * 75)
    print("V3 INSTRUMENT NORMALIZATION AUDIT")
    print("=" * 75)

    print(f"Project : {PROJECT_ROOT}")
    print(f"Data    : {DATA_ROOT}")
    print(f"Output  : {OUTPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_ROOT}"
        )

    files = sorted(
        p for p in DATA_ROOT.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".txt", ".sr", ".asd"}
    )

    print("\nDISCOVERED FILES")
    print("-" * 75)
    print(f"Files found: {len(files)}")

    spectrum_rows = []
    region_rows = []
    error_rows = []

    reference_wavelength = None

    # --------------------------------------------------------
    # READ AND AUDIT EACH FILE
    # --------------------------------------------------------

    for file_path in files:

        category = get_category(file_path)

        if category == "UNKNOWN":
            continue

        try:
            (
                wavelength,
                raw,
                reflectance,
                instrument,
                conversion
            ) = read_spectrum(file_path)

            if len(wavelength) != EXPECTED_BANDS:
                warnings.warn(
                    f"Unexpected band count: {file_path.name}"
                )

            if reference_wavelength is None:
                reference_wavelength = wavelength.copy()

            same_grid = (
                len(wavelength) == len(reference_wavelength)
                and np.allclose(
                    wavelength,
                    reference_wavelength,
                    atol=0.01
                )
            )

            if not same_grid:
                grid_status = "DIFFERENT"
            else:
                grid_status = "MATCH"

            # Raw and normalized statistics.
            raw_min = float(np.min(raw))
            raw_max = float(np.max(raw))

            norm_min = float(np.min(reflectance))
            norm_max = float(np.max(reflectance))

            raw_above_one = int(np.sum(raw > 1.0))
            norm_above_one = int(np.sum(reflectance > 1.0))

            negative_count = int(np.sum(reflectance < 0))

            row = {
                "category": category,
                "instrument": instrument,
                "filename": file_path.name,
                "path": str(file_path),
                "conversion": conversion,
                "bands": len(wavelength),
                "wavelength_min_nm": float(np.min(wavelength)),
                "wavelength_max_nm": float(np.max(wavelength)),
                "wavelength_grid_status": grid_status,
                "raw_min": raw_min,
                "raw_max": raw_max,
                "raw_mean": float(np.mean(raw)),
                "raw_median": float(np.median(raw)),
                "raw_values_above_1": raw_above_one,
                "normalized_min": norm_min,
                "normalized_max": norm_max,
                "normalized_mean": float(np.mean(reflectance)),
                "normalized_median": float(np.median(reflectance)),
                "normalized_std": float(np.std(reflectance)),
                "normalized_p95": float(np.percentile(reflectance, 95)),
                "normalized_values_above_1": norm_above_one,
                "negative_values": negative_count,
                "fraction_above_1": (
                    norm_above_one / len(reflectance)
                ),
            }

            spectrum_rows.append(row)

            # Region-wise statistics.
            for region_name, (start, end) in REGIONS.items():

                mask = get_region_mask(
                    wavelength,
                    start,
                    end
                )

                region_values = reflectance[mask]

                if len(region_values) == 0:
                    continue

                region_rows.append({
                    "category": category,
                    "instrument": instrument,
                    "filename": file_path.name,
                    "region": region_name,
                    "wavelength_start_nm": start,
                    "wavelength_end_nm": end,
                    "bands": len(region_values),
                    "mean_reflectance": float(
                        np.mean(region_values)
                    ),
                    "median_reflectance": float(
                        np.median(region_values)
                    ),
                    "std_reflectance": float(
                        np.std(region_values)
                    ),
                    "max_reflectance": float(
                        np.max(region_values)
                    ),
                    "values_above_1": int(
                        np.sum(region_values > 1.0)
                    ),
                })

        except Exception as exc:
            error_rows.append({
                "category": category,
                "filename": file_path.name,
                "error": str(exc),
            })

    spectra_df = pd.DataFrame(spectrum_rows)
    regions_df = pd.DataFrame(region_rows)
    errors_df = pd.DataFrame(error_rows)

    if spectra_df.empty:
        raise RuntimeError(
            "No spectra could be loaded. Check folder structure and headers."
        )

    # --------------------------------------------------------
    # SAVE DETAILED CSV FILES
    # --------------------------------------------------------

    spectra_path = OUTPUT_DIR / "spectrum_normalization_audit.csv"
    regions_path = OUTPUT_DIR / "region_normalization_audit.csv"
    errors_path = OUTPUT_DIR / "normalization_loading_errors.csv"

    spectra_df.to_csv(spectra_path, index=False)
    regions_df.to_csv(regions_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    # --------------------------------------------------------
    # INSTRUMENT AND CATEGORY COUNTS
    # --------------------------------------------------------

    counts = (
        spectra_df
        .groupby(["category", "instrument"])
        .size()
        .unstack(fill_value=0)
    )

    for instrument in ["ASD", "SR-6500"]:
        if instrument not in counts.columns:
            counts[instrument] = 0

    counts = counts[["ASD", "SR-6500"]]
    counts["Total"] = counts.sum(axis=1)

    print("\nACTUAL CATEGORY / INSTRUMENT COUNTS")
    print("-" * 75)
    print(counts.to_string())

    print(
        f"\nTotal loaded: {len(spectra_df)}"
        f"\nLoading errors: {len(errors_df)}"
    )

    # --------------------------------------------------------
    # EXPECTED COUNT COMPARISON
    # --------------------------------------------------------

    print("\nEXPECTED VS ACTUAL COUNTS")
    print("-" * 75)

    count_mismatches = []

    for category, expected in EXPECTED_COUNTS.items():

        for instrument in ["ASD", "SR-6500"]:

            actual = int(
                counts.loc[category, instrument]
                if category in counts.index
                else 0
            )

            expected_value = expected[instrument]

            status = "OK" if actual == expected_value else "CHECK"

            print(
                f"{category:>3} | {instrument:8} | "
                f"Expected={expected_value:3} | "
                f"Actual={actual:3} | {status}"
            )

            if actual != expected_value:
                count_mismatches.append(
                    (category, instrument, expected_value, actual)
                )

    # --------------------------------------------------------
    # REFLECTANCE SUMMARY BY INSTRUMENT
    # --------------------------------------------------------

    instrument_summary = (
        spectra_df
        .groupby("instrument")
        .agg(
            spectra=("filename", "count"),
            mean=("normalized_mean", "mean"),
            median=("normalized_median", "median"),
            mean_spectrum_std=("normalized_std", "mean"),
            mean_p95=("normalized_p95", "mean"),
            average_max=("normalized_max", "mean"),
            highest_max=("normalized_max", "max"),
            spectra_with_values_above_1=(
                "normalized_values_above_1",
                lambda x: int((x > 0).sum())
            ),
        )
        .reset_index()
    )

    instrument_path = OUTPUT_DIR / "instrument_reflectance_summary.csv"
    instrument_summary.to_csv(instrument_path, index=False)

    print("\nREFLECTANCE SUMMARY BY INSTRUMENT")
    print("-" * 75)
    print(instrument_summary.round(6).to_string(index=False))

    # --------------------------------------------------------
    # SUMMARY BY CATEGORY AND INSTRUMENT
    # --------------------------------------------------------

    category_summary = (
        spectra_df
        .groupby(["category", "instrument"])
        .agg(
            spectra=("filename", "count"),
            mean_reflectance=("normalized_mean", "mean"),
            median_reflectance=("normalized_median", "mean"),
            mean_spectrum_std=("normalized_std", "mean"),
            average_max=("normalized_max", "mean"),
            highest_max=("normalized_max", "max"),
            spectra_with_values_above_1=(
                "normalized_values_above_1",
                lambda x: int((x > 0).sum())
            ),
        )
        .reset_index()
    )

    category_path = OUTPUT_DIR / "category_instrument_reflectance_summary.csv"
    category_summary.to_csv(category_path, index=False)

    print("\nCATEGORY / INSTRUMENT REFLECTANCE SUMMARY")
    print("-" * 75)
    print(category_summary.round(6).to_string(index=False))

    # --------------------------------------------------------
    # WAVELENGTH GRID VALIDATION
    # --------------------------------------------------------

    print("\nWAVELENGTH GRID VALIDATION")
    print("-" * 75)

    grid_matches = int(
        (spectra_df["wavelength_grid_status"] == "MATCH").sum()
    )

    grid_different = int(
        (spectra_df["wavelength_grid_status"] == "DIFFERENT").sum()
    )

    print(f"Reference bands: {EXPECTED_BANDS}")
    print(f"Reference range: {EXPECTED_MIN_WAVELENGTH}-{EXPECTED_MAX_WAVELENGTH} nm")
    print(f"Matching grids : {grid_matches}")
    print(f"Different grids: {grid_different}")

    if reference_wavelength is not None:
        print(
            f"Actual range   : "
            f"{reference_wavelength.min():.1f}-"
            f"{reference_wavelength.max():.1f} nm"
        )

        print(
            f"Unique spacing : "
            f"{np.median(np.diff(reference_wavelength)):.4f} nm "
            "(median)"
        )

    # --------------------------------------------------------
    # HIGH REFLECTANCE / OUTLIER REPORT
    # --------------------------------------------------------

    outliers_df = spectra_df[
        (spectra_df["normalized_max"] > HIGH_REFLECTANCE_WARNING)
        | (spectra_df["normalized_min"] < 0)
        | (spectra_df["wavelength_grid_status"] == "DIFFERENT")
    ].copy()

    outliers_df = outliers_df.sort_values(
        "normalized_max",
        ascending=False
    )

    outliers_path = OUTPUT_DIR / "possible_spectral_outliers.csv"
    outliers_df.to_csv(outliers_path, index=False)

    print("\nPOSSIBLE SPECTRAL OUTLIERS")
    print("-" * 75)
    print(
        "Spectra with normalized maximum > 1, "
        "negative values or different wavelength grids:",
        len(outliers_df)
    )

    if not outliers_df.empty:
        columns = [
            "category",
            "instrument",
            "filename",
            "normalized_min",
            "normalized_max",
            "normalized_mean",
            "normalized_values_above_1",
            "wavelength_grid_status",
        ]

        print(
            outliers_df[columns]
            .head(15)
            .round(5)
            .to_string(index=False)
        )
    else:
        print("No spectra met the diagnostic outlier criteria.")

    # --------------------------------------------------------
    # REGION SUMMARY
    # --------------------------------------------------------

    region_summary = (
        regions_df
        .groupby(["region", "category", "instrument"])
        .agg(
            spectra=("filename", "count"),
            mean_reflectance=("mean_reflectance", "mean"),
            median_reflectance=("median_reflectance", "mean"),
            average_max=("max_reflectance", "mean"),
        )
        .reset_index()
    )

    region_summary_path = (
        OUTPUT_DIR / "region_instrument_summary.csv"
    )

    region_summary.to_csv(
        region_summary_path,
        index=False
    )

    print("\nREGIONAL REFLECTANCE SUMMARY")
    print("-" * 75)
    print(region_summary.round(5).to_string(index=False))

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    # Plot 1: Spectrum mean distribution by instrument.
    plt.figure(figsize=(9, 6))

    for instrument in ["ASD", "SR-6500"]:
        values = spectra_df.loc[
            spectra_df["instrument"] == instrument,
            "normalized_mean"
        ]

        if len(values):
            plt.hist(
                values,
                bins=20,
                alpha=0.5,
                label=instrument
            )

    plt.xlabel("Mean normalized reflectance")
    plt.ylabel("Number of spectra")
    plt.title("Mean Reflectance Distribution by Instrument")
    plt.legend()
    plt.tight_layout()

    plot1 = OUTPUT_DIR / "instrument_mean_reflectance.png"
    plt.savefig(plot1, dpi=200)
    plt.close()

    # Plot 2: Maximum reflectance by category/instrument.
    plt.figure(figsize=(10, 6))

    plot_groups = []

    for category in ["L", "TA", "SC"]:
        for instrument in ["ASD", "SR-6500"]:

            values = spectra_df.loc[
                (spectra_df["category"] == category)
                & (spectra_df["instrument"] == instrument),
                "normalized_max"
            ]

            if len(values):
                plot_groups.append(
                    (f"{category}-{instrument}", values.to_numpy())
                )

    if plot_groups:
        plt.boxplot(
        [values for _, values in plot_groups],
        tick_labels=[name for name, _ in plot_groups]
        )

        plt.ylabel("Maximum normalized reflectance")
        plt.title("Maximum Reflectance by Category and Instrument")
        plt.xticks(rotation=30)
        plt.tight_layout()

        plot2 = OUTPUT_DIR / "maximum_reflectance_boxplot.png"
        plt.savefig(plot2, dpi=200)
        plt.close()

    # Plot 3: Regional mean reflectance.
    if not regions_df.empty:

        regional_plot = (
            regions_df
            .groupby(["region", "instrument"])["mean_reflectance"]
            .mean()
            .unstack()
        )

        regional_plot.plot(
            kind="bar",
            figsize=(10, 6)
        )

        plt.ylabel("Mean reflectance")
        plt.title("Regional Mean Reflectance by Instrument")
        plt.xticks(rotation=0)
        plt.tight_layout()

        plot3 = OUTPUT_DIR / "regional_instrument_comparison.png"
        plt.savefig(plot3, dpi=200)
        plt.close()

    # --------------------------------------------------------
    # FINAL DIAGNOSTIC SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL AUDIT SUMMARY")
    print("=" * 75)

    print(f"Spectra loaded                  : {len(spectra_df)}")
    print(f"Loading errors                  : {len(errors_df)}")
    print(f"ASD spectra                     : {int((spectra_df['instrument'] == 'ASD').sum())}")
    print(f"SR-6500 spectra                 : {int((spectra_df['instrument'] == 'SR-6500').sum())}")
    print(f"Spectra with normalized max > 1 : {int((spectra_df['normalized_max'] > 1).sum())}")
    print(f"Spectra with negative values    : {int((spectra_df['normalized_min'] < 0).sum())}")
    print(f"Different wavelength grids      : {grid_different}")
    print(f"Count mismatches                : {len(count_mismatches)}")

    if count_mismatches:
        print("\nWARNING: Expected and actual instrument counts differ.")
    else:
        print("\nInstrument/category counts match the configured expectations.")

    print("\nOUTPUT FILES")
    print("-" * 75)

    for path in [
        spectra_path,
        regions_path,
        errors_path,
        instrument_path,
        category_path,
        outliers_path,
        region_summary_path,
        plot1,
        plot2,
        plot3,
    ]:
        if path.exists():
            print(path)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
