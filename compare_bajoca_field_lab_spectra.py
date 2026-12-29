
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
)

FIELD_ROOT = DATABASE_ROOT / "Field spectra" / "Raw" / "TA"

LAB_ROOT = DATABASE_ROOT / "Lab spectra" / "Raw spectra" / "TA"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "bajoca_field_lab_comparison"
)

PLOT_DIR = OUTPUT_ROOT / "plots"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SAMPLE DEFINITIONS
# ============================================================

SAMPLES = {
    "472.2_altered": {
        "field": "TA.LP.BJ.472.2f.asd.txt",
        "lab": "TA.LP.BJ.472.2.asd.txt",
        "description": "Altered pegmatite with petalite",
    },

    "472.3_fresh": {
        "field": "TA.LP.BJ.472.3f.asd.txt",
        "lab": "TA.LP.BJ.472.3.asd.txt",
        "description": "Fresh pegmatite with petalite",
    },
}


# ============================================================
# 3. SETTINGS
# ============================================================

SWIR_START = 1800
SWIR_END = 2000

ABOVE_ONE_THRESHOLD = 1.0


# ============================================================
# 4. READ RAW SPECTRAL FILE
# ============================================================

def read_spectrum(file_path):

    wavelengths = []
    reflectance = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            parts = line.strip().replace(",", " ").split()

            if len(parts) < 2:
                continue

            try:

                wavelength = float(parts[0])
                value = float(parts[1])

            except ValueError:

                # Ignore headers and non-numeric rows.
                continue

            if (
                np.isfinite(wavelength)
                and np.isfinite(value)
            ):

                wavelengths.append(wavelength)
                reflectance.append(value)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:

        raise ValueError(
            f"No valid spectral data found in {file_path}"
        )

    if len(wavelengths) != len(reflectance):

        raise ValueError(
            f"Wavelength and reflectance lengths differ: {file_path}"
        )

    # Sort by wavelength.
    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    # Reject duplicate wavelengths rather than silently averaging them.
    if len(np.unique(wavelengths)) != len(wavelengths):

        raise ValueError(
            f"Duplicate wavelengths found in {file_path}"
        )

    return wavelengths, reflectance


# ============================================================
# 5. ALIGN FIELD AND LABORATORY WAVELENGTHS
# ============================================================

def align_spectra(
    field_wavelengths,
    field_values,
    lab_wavelengths,
    lab_values
):

    # Find wavelength range shared by both spectra.
    lower = max(
        field_wavelengths.min(),
        lab_wavelengths.min()
    )

    upper = min(
        field_wavelengths.max(),
        lab_wavelengths.max()
    )

    if lower >= upper:

        raise ValueError(
            "Field and laboratory spectra have no common "
            "wavelength range."
        )

    # Use field wavelengths inside the common range.
    mask = (
        (field_wavelengths >= lower)
        & (field_wavelengths <= upper)
    )

    common_wavelengths = field_wavelengths[mask]

    common_field = field_values[mask]

    # Interpolate lab values only if wavelength grids differ.
    common_lab = np.interp(
        common_wavelengths,
        lab_wavelengths,
        lab_values
    )

    return common_wavelengths, common_field, common_lab


# ============================================================
# 6. CALCULATE SPECTRAL METRICS
# ============================================================

def calculate_metrics(values, wavelengths):

    peak_index = np.argmax(values)

    return {

        "number_of_bands": len(values),

        "minimum_reflectance": float(np.min(values)),

        "maximum_reflectance": float(np.max(values)),

        "mean_reflectance": float(np.mean(values)),

        "median_reflectance": float(np.median(values)),

        "standard_deviation": float(np.std(values)),

        "measurements_above_1": int(
            np.sum(values > ABOVE_ONE_THRESHOLD)
        ),

        "percentage_above_1": float(
            np.mean(values > ABOVE_ONE_THRESHOLD) * 100
        ),

        "peak_wavelength_nm": float(
            wavelengths[peak_index]
        ),

    }


def calculate_rmse(field_values, lab_values):

    return float(
        np.sqrt(
            np.mean(
                (field_values - lab_values) ** 2
            )
        )
    )


def calculate_sam(field_values, lab_values):

    dot_product = np.dot(field_values, lab_values)

    field_norm = np.linalg.norm(field_values)

    lab_norm = np.linalg.norm(lab_values)

    if field_norm == 0 or lab_norm == 0:

        return np.nan

    cosine = dot_product / (field_norm * lab_norm)

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.arccos(cosine)

    return float(np.degrees(angle))


def calculate_correlation(field_values, lab_values):

    if (
        np.std(field_values) == 0
        or np.std(lab_values) == 0
    ):

        return np.nan

    return float(
        np.corrcoef(field_values, lab_values)[0, 1]
    )


# ============================================================
# 7. PROCESS ONE SAMPLE PAIR
# ============================================================

def process_sample(sample_id, sample_info):

    field_path = FIELD_ROOT / sample_info["field"]

    lab_path = LAB_ROOT / sample_info["lab"]

    print("\n" + "=" * 65)
    print(f"PROCESSING SAMPLE: {sample_id}")
    print("=" * 65)

    if not field_path.exists():

        raise FileNotFoundError(
            f"Field spectrum not found:\n{field_path}"
        )

    if not lab_path.exists():

        raise FileNotFoundError(
            f"Laboratory spectrum not found:\n{lab_path}"
        )

    # Read raw spectra.
    field_wavelengths, field_values = read_spectrum(field_path)

    lab_wavelengths, lab_values = read_spectrum(lab_path)

    print(
        f"Field bands: {len(field_wavelengths)}"
    )

    print(
        f"Laboratory bands: {len(lab_wavelengths)}"
    )

    print(
        f"Field wavelength range: "
        f"{field_wavelengths.min():.1f}–"
        f"{field_wavelengths.max():.1f} nm"
    )

    print(
        f"Laboratory wavelength range: "
        f"{lab_wavelengths.min():.1f}–"
        f"{lab_wavelengths.max():.1f} nm"
    )

    # Align wavelength grids.
    wavelengths, field, lab = align_spectra(
        field_wavelengths,
        field_values,
        lab_wavelengths,
        lab_values
    )

    # Calculate full-spectrum metrics.
    field_metrics = calculate_metrics(field, wavelengths)

    lab_metrics = calculate_metrics(lab, wavelengths)

    difference = field - lab

    rmse = calculate_rmse(field, lab)

    sam = calculate_sam(field, lab)

    correlation = calculate_correlation(field, lab)

    # SWIR-3 metrics.
    swir_mask = (
        (wavelengths >= SWIR_START)
        & (wavelengths <= SWIR_END)
    )

    if not np.any(swir_mask):

        raise ValueError(
            "No common measurements in the requested SWIR region."
        )

    swir_wavelengths = wavelengths[swir_mask]

    swir_field = field[swir_mask]

    swir_lab = lab[swir_mask]

    swir_difference = swir_field - swir_lab

    swir_rmse = calculate_rmse(
        swir_field,
        swir_lab
    )

    swir_sam = calculate_sam(
        swir_field,
        swir_lab
    )

    # Detailed wavelength data.
    details = pd.DataFrame({

        "wavelength_nm": wavelengths,

        "field_reflectance": field,

        "lab_reflectance": lab,

        "field_minus_lab": difference,

        "absolute_difference": np.abs(difference),

        "field_above_1": field > 1.0,

        "lab_above_1": lab > 1.0,

    })

    details["sample_id"] = sample_id

    # Save individual wavelength comparison.
    details.to_csv(
        OUTPUT_ROOT / f"{sample_id}_wavelength_comparison.csv",
        index=False
    )

    # Metrics summary.
    result = {

        "sample_id": sample_id,

        "description": sample_info["description"],

        "field_filename": field_path.name,

        "lab_filename": lab_path.name,

        "common_bands": len(wavelengths),

        "common_wavelength_start_nm": wavelengths.min(),

        "common_wavelength_end_nm": wavelengths.max(),

        "field_maximum_reflectance": field_metrics[
            "maximum_reflectance"
        ],

        "field_peak_wavelength_nm": field_metrics[
            "peak_wavelength_nm"
        ],

        "field_mean_reflectance": field_metrics[
            "mean_reflectance"
        ],

        "field_bands_above_1": field_metrics[
            "measurements_above_1"
        ],

        "lab_maximum_reflectance": lab_metrics[
            "maximum_reflectance"
        ],

        "lab_peak_wavelength_nm": lab_metrics[
            "peak_wavelength_nm"
        ],

        "lab_mean_reflectance": lab_metrics[
            "mean_reflectance"
        ],

        "lab_bands_above_1": lab_metrics[
            "measurements_above_1"
        ],

        "full_spectrum_rmse": rmse,

        "full_spectrum_sam_degrees": sam,

        "full_spectrum_correlation": correlation,

        "swir3_field_maximum": float(np.max(swir_field)),

        "swir3_lab_maximum": float(np.max(swir_lab)),

        "swir3_field_bands_above_1": int(
            np.sum(swir_field > 1.0)
        ),

        "swir3_lab_bands_above_1": int(
            np.sum(swir_lab > 1.0)
        ),

        "swir3_field_mean": float(np.mean(swir_field)),

        "swir3_lab_mean": float(np.mean(swir_lab)),

        "swir3_rmse": swir_rmse,

        "swir3_sam_degrees": swir_sam,

        "swir3_mean_field_minus_lab": float(
            np.mean(swir_difference)
        ),

    }

    # ========================================================
    # PLOT 1: FULL SPECTRUM
    # ========================================================

    plt.figure(figsize=(15, 7))

    plt.plot(
        wavelengths,
        field,
        label="Field spectrum",
        linewidth=1.3
    )

    plt.plot(
        wavelengths,
        lab,
        label="Laboratory spectrum",
        linewidth=1.3
    )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")

    plt.title(
        f"{sample_id}: Field vs Laboratory Spectrum"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_full_spectrum.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 2: SWIR-3 DETAIL
    # ========================================================

    plt.figure(figsize=(14, 7))

    plt.plot(
        swir_wavelengths,
        swir_field,
        label="Field spectrum",
        linewidth=1.5
    )

    plt.plot(
        swir_wavelengths,
        swir_lab,
        label="Laboratory spectrum",
        linewidth=1.5
    )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")

    plt.title(
        f"{sample_id}: SWIR-3 Comparison "
        f"({SWIR_START}–{SWIR_END} nm)"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_swir3.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 3: FIELD-LAB DIFFERENCE
    # ========================================================

    plt.figure(figsize=(14, 6))

    plt.plot(
        wavelengths,
        difference,
        linewidth=1.2,
        label="Field - Laboratory"
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.axvspan(
        SWIR_START,
        SWIR_END,
        alpha=0.15,
        label="SWIR-3 investigation region"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance difference")

    plt.title(
        f"{sample_id}: Field minus Laboratory Difference"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_difference.png",
        dpi=300
    )

    plt.close()

    print("\nRESULTS")
    print("-" * 65)

    print(
        f"Field maximum: "
        f"{field_metrics['maximum_reflectance']:.5f}"
    )

    print(
        f"Laboratory maximum: "
        f"{lab_metrics['maximum_reflectance']:.5f}"
    )

    print(
        f"Full-spectrum RMSE: {rmse:.6f}"
    )

    print(
        f"Full-spectrum SAM: {sam:.4f} degrees"
    )

    print(
        f"Full-spectrum correlation: {correlation:.5f}"
    )

    print(
        f"SWIR-3 field maximum: {np.max(swir_field):.5f}"
    )

    print(
        f"SWIR-3 laboratory maximum: {np.max(swir_lab):.5f}"
    )

    print(
        f"SWIR-3 field measurements above 1: "
        f"{np.sum(swir_field > 1.0)}"
    )

    print(
        f"SWIR-3 lab measurements above 1: "
        f"{np.sum(swir_lab > 1.0)}"
    )

    return result, details


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("\nBAJOCA FIELD-LAB SPECTRAL COMPARISON")
    print("=" * 65)

    results = []
    all_details = []

    errors = []

    for sample_id, sample_info in SAMPLES.items():

        try:

            result, details = process_sample(
                sample_id,
                sample_info
            )

            results.append(result)

            all_details.append(details)

        except Exception as error:

            print(f"\nERROR processing {sample_id}: {error}")

            errors.append({

                "sample_id": sample_id,

                "error": str(error),

            })

    # ========================================================
    # SAVE COMBINED RESULTS
    # ========================================================

    if results:

        summary_df = pd.DataFrame(results)

        summary_df.to_csv(
            OUTPUT_ROOT / "bajoca_field_lab_metrics.csv",
            index=False
        )

        summary_df.to_excel(
            OUTPUT_ROOT / "bajoca_field_lab_metrics.xlsx",
            index=False
        )

    if all_details:

        combined_details = pd.concat(
            all_details,
            ignore_index=True
        )

        combined_details.to_csv(
            OUTPUT_ROOT / "bajoca_all_wavelength_comparisons.csv",
            index=False
        )

    # ========================================================
    # COMBINED SWIR-3 PLOT
    # ========================================================

    if results:

        plt.figure(figsize=(13, 6))

        sample_labels = [
            item["sample_id"]
            for item in results
        ]

        field_maxima = [
            item["swir3_field_maximum"]
            for item in results
        ]

        lab_maxima = [
            item["swir3_lab_maximum"]
            for item in results
        ]

        x = np.arange(len(sample_labels))

        width = 0.35

        plt.bar(
            x - width / 2,
            field_maxima,
            width,
            label="Field"
        )

        plt.bar(
            x + width / 2,
            lab_maxima,
            width,
            label="Laboratory"
        )

        plt.axhline(
            1.0,
            linestyle="--",
            label="Reflectance = 1.0"
        )

        plt.xticks(x, sample_labels)

        plt.ylabel("Maximum reflectance")

        plt.title(
            "Field vs Laboratory Maximum Reflectance in SWIR-3"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / "combined_swir3_maximum_comparison.png",
            dpi=300
        )

        plt.close()

    # ========================================================
    # SAVE ERRORS
    # ========================================================

    pd.DataFrame(errors).to_csv(
        OUTPUT_ROOT / "comparison_errors.csv",
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)

    print(f"Successfully compared pairs: {len(results)}")

    print(f"Failed pairs: {len(errors)}")

    print(f"\nOutput directory:\n{OUTPUT_ROOT}")

    print("\nOriginal spectral files were not modified.")

    if errors:

        print("\nPlease inspect comparison_errors.csv.")

    if len(results) < len(SAMPLES):

        print(
            "\nWARNING: Not all sample pairs were successfully "
            "compared. Do not interpret the results as a complete "
            "two-pair experiment."
        )


if __name__ == "__main__":
    main()
