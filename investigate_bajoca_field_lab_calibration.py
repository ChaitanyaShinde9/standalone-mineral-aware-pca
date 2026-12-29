
from pathlib import Path
import re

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
    / "bajoca_calibration_investigation"
)

PLOT_DIR = OUTPUT_ROOT / "plots"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SETTINGS
# ============================================================

BAJOCA_CODE = ".BJ."

SWIR_START = 1800
SWIR_END = 2000

ABOVE_ONE = 1.0

HEADER_LINES_TO_SAVE = 40

# Keywords that may indicate instrument/calibration information.
METADATA_KEYWORDS = [
    "instrument",
    "spectrometer",
    "spectral",
    "sensor",
    "calibration",
    "calibrat",
    "reference",
    "white",
    "white reference",
    "dark",
    "dark reference",
    "reflectance",
    "irradiance",
    "measurement",
    "integration",
    "scan",
    "average",
    "operator",
    "date",
    "time",
    "temperature",
    "humidity",
    "panel",
    "asd",
    "fieldspec",
    "sr-6500",
]


# ============================================================
# 3. READ SPECTRAL FILE AND PRESERVE HEADER INFORMATION
# ============================================================

def read_spectrum(file_path):

    wavelengths = []
    reflectance = []
    header_lines = []
    numeric_rows = 0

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

            parts = re.split(r"[\s,;]+", stripped)

            if len(parts) < 2:
                header_lines.append(stripped)
                continue

            try:
                wavelength = float(parts[0])
                value = float(parts[1])

            except ValueError:
                header_lines.append(stripped)
                continue

            if not (
                np.isfinite(wavelength)
                and np.isfinite(value)
            ):
                continue

            wavelengths.append(wavelength)
            reflectance.append(value)
            numeric_rows += 1

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:
        raise ValueError("No numeric spectral measurements found.")

    # Sort by wavelength.
    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    if len(np.unique(wavelengths)) != len(wavelengths):
        raise ValueError("Duplicate wavelengths detected.")

    return {
        "wavelengths": wavelengths,
        "reflectance": reflectance,
        "header_lines": header_lines,
        "numeric_rows": numeric_rows,
    }


# ============================================================
# 4. EXTRACT POSSIBLE METADATA FROM FILE HEADERS
# ============================================================

def extract_metadata(header_lines):

    selected = []

    for line in header_lines:

        lower = line.lower()

        if any(
            keyword in lower
            for keyword in METADATA_KEYWORDS
        ):

            selected.append(line)

    return selected


def identify_instrument(header_lines):

    text = " ".join(header_lines).lower()

    if "fieldspec" in text or "field spec" in text:
        return "FieldSpec mentioned in header"

    if "sr-6500" in text or "sr 6500" in text:
        return "SR-6500 mentioned in header"

    if "asd" in text:
        return "ASD mentioned in header"

    return "Not identified from header"


# ============================================================
# 5. FIND BAJOCA FILES
# ============================================================

def find_bajoca_files(folder):

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(folder.glob("*.txt"))

    bajoca_files = [
        path for path in files
        if BAJOCA_CODE in path.name.upper()
    ]

    return bajoca_files


# ============================================================
# 6. NORMALIZE FILE NAMES FOR PAIRING
# ============================================================

def normalized_sample_id(filename):

    name = filename

    # Remove the .txt wrapper.
    if name.lower().endswith(".txt"):
        name = name[:-4]

    # Remove .asd extension.
    if name.lower().endswith(".asd"):
        name = name[:-4]

    # Remove final field suffix "f".
    # Example: TA.LP.BJ.472.2f -> TA.LP.BJ.472.2
    if name.lower().endswith("f"):
        name = name[:-1]

    return name.lower()


# ============================================================
# 7. BASIC SPECTRAL STATISTICS
# ============================================================

def calculate_statistics(wavelengths, values):

    peak_index = np.argmax(values)

    return {

        "number_of_bands": len(values),

        "wavelength_min_nm": float(np.min(wavelengths)),

        "wavelength_max_nm": float(np.max(wavelengths)),

        "minimum_reflectance": float(np.min(values)),

        "maximum_reflectance": float(np.max(values)),

        "mean_reflectance": float(np.mean(values)),

        "median_reflectance": float(np.median(values)),

        "std_reflectance": float(np.std(values)),

        "measurements_above_1": int(
            np.sum(values > ABOVE_ONE)
        ),

        "percentage_above_1": float(
            np.mean(values > ABOVE_ONE) * 100
        ),

        "peak_wavelength_nm": float(
            wavelengths[peak_index]
        ),

        "peak_reflectance": float(
            values[peak_index]
        ),

    }


# ============================================================
# 8. IDENTIFY CONTIGUOUS REGIONS ABOVE 1
# ============================================================

def find_above_one_regions(wavelengths, values, filename):

    mask = values > ABOVE_ONE

    indices = np.where(mask)[0]

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1
    )

    results = []

    for group in groups:

        start = group[0]
        end = group[-1]

        peak_index = group[np.argmax(values[group])]

        results.append({

            "filename": filename,

            "start_wavelength_nm": float(
                wavelengths[start]
            ),

            "end_wavelength_nm": float(
                wavelengths[end]
            ),

            "number_of_bands": len(group),

            "maximum_reflectance": float(
                values[peak_index]
            ),

            "peak_wavelength_nm": float(
                wavelengths[peak_index]
            ),

        })

    return results


# ============================================================
# 9. CREATE FILE HEADER AUDIT
# ============================================================

def audit_file(path, dataset_type):

    data = read_spectrum(path)

    wavelengths = data["wavelengths"]
    values = data["reflectance"]
    headers = data["header_lines"]

    stats = calculate_statistics(
        wavelengths,
        values
    )

    metadata = extract_metadata(headers)

    result = {

        "dataset": dataset_type,

        "filename": path.name,

        "sample_id": normalized_sample_id(path.name),

        "instrument_identification": identify_instrument(
            headers
        ),

        "header_line_count": len(headers),

        "numeric_rows": data["numeric_rows"],

        "header_metadata_matches": len(metadata),

        **stats,

        "metadata_header_text": " | ".join(metadata),

        "first_header_lines": " | ".join(
            headers[:HEADER_LINES_TO_SAVE]
        ),

    }

    return result, data


# ============================================================
# 10. ALIGN TWO SPECTRA
# ============================================================

def align_spectra(field_data, lab_data):

    field_wavelengths = field_data["wavelengths"]
    field_values = field_data["reflectance"]

    lab_wavelengths = lab_data["wavelengths"]
    lab_values = lab_data["reflectance"]

    lower = max(
        field_wavelengths.min(),
        lab_wavelengths.min()
    )

    upper = min(
        field_wavelengths.max(),
        lab_wavelengths.max()
    )

    mask = (
        (field_wavelengths >= lower)
        & (field_wavelengths <= upper)
    )

    wavelengths = field_wavelengths[mask]

    field = field_values[mask]

    lab = np.interp(
        wavelengths,
        lab_wavelengths,
        lab_values
    )

    return wavelengths, field, lab


# ============================================================
# 11. NORMALIZED SHAPE COMPARISON
# ============================================================

def min_max_normalize(values):

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum == minimum:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)


# ============================================================
# 12. PROCESS FIELD-LAB PAIR
# ============================================================

def process_pair(sample_id, field_path, lab_path):

    field_data = read_spectrum(field_path)
    lab_data = read_spectrum(lab_path)

    wavelengths, field, lab = align_spectra(
        field_data,
        lab_data
    )

    swir_mask = (
        (wavelengths >= SWIR_START)
        & (wavelengths <= SWIR_END)
    )

    swir_wavelengths = wavelengths[swir_mask]

    swir_field = field[swir_mask]
    swir_lab = lab[swir_mask]

    if len(swir_wavelengths) == 0:
        raise ValueError("No common SWIR-3 wavelengths.")

    difference = field - lab

    swir_difference = swir_field - swir_lab

    # Normalize separately to compare spectral shapes.
    field_normalized = min_max_normalize(swir_field)
    lab_normalized = min_max_normalize(swir_lab)

    normalized_shape_rmse = float(
        np.sqrt(
            np.mean(
                (field_normalized - lab_normalized) ** 2
            )
        )
    )

    field_peak_index = np.argmax(swir_field)
    lab_peak_index = np.argmax(swir_lab)

    field_peak_wavelength = swir_wavelengths[
        field_peak_index
    ]

    lab_peak_wavelength = swir_wavelengths[
        lab_peak_index
    ]

    field_above_one_regions = find_above_one_regions(
        swir_wavelengths,
        swir_field,
        field_path.name
    )

    lab_above_one_regions = find_above_one_regions(
        swir_wavelengths,
        swir_lab,
        lab_path.name
    )

    result = {

        "sample_id": sample_id,

        "field_filename": field_path.name,

        "lab_filename": lab_path.name,

        "common_bands": len(wavelengths),

        "swir3_bands": len(swir_wavelengths),

        "field_swir3_maximum": float(
            np.max(swir_field)
        ),

        "lab_swir3_maximum": float(
            np.max(swir_lab)
        ),

        "field_swir3_mean": float(
            np.mean(swir_field)
        ),

        "lab_swir3_mean": float(
            np.mean(swir_lab)
        ),

        "field_swir3_above_1": int(
            np.sum(swir_field > 1.0)
        ),

        "lab_swir3_above_1": int(
            np.sum(swir_lab > 1.0)
        ),

        "field_swir3_peak_wavelength_nm": float(
            field_peak_wavelength
        ),

        "lab_swir3_peak_wavelength_nm": float(
            lab_peak_wavelength
        ),

        "swir3_mean_difference": float(
            np.mean(swir_difference)
        ),

        "swir3_median_difference": float(
            np.median(swir_difference)
        ),

        "swir3_difference_std": float(
            np.std(swir_difference)
        ),

        "swir3_rmse": float(
            np.sqrt(np.mean(swir_difference ** 2))
        ),

        "swir3_normalized_shape_rmse": (
            normalized_shape_rmse
        ),

    }

    # Save detailed comparison.
    details = pd.DataFrame({

        "wavelength_nm": wavelengths,

        "field_reflectance": field,

        "lab_reflectance": lab,

        "field_minus_lab": difference,

        "absolute_difference": np.abs(difference),

    })

    details["sample_id"] = sample_id

    details.to_csv(
        OUTPUT_ROOT / f"{sample_id}_calibration_comparison.csv",
        index=False
    )

    # Save normalized SWIR-3 shape comparison.
    normalized_details = pd.DataFrame({

        "wavelength_nm": swir_wavelengths,

        "field_original": swir_field,

        "lab_original": swir_lab,

        "field_minmax_normalized": field_normalized,

        "lab_minmax_normalized": lab_normalized,

    })

    normalized_details.to_csv(
        OUTPUT_ROOT / f"{sample_id}_normalized_swir3.csv",
        index=False
    )

    # ========================================================
    # PLOT 1: ORIGINAL SWIR-3 SPECTRA
    # ========================================================

    plt.figure(figsize=(14, 7))

    plt.plot(
        swir_wavelengths,
        swir_field,
        label="Field",
        linewidth=1.5
    )

    plt.plot(
        swir_wavelengths,
        swir_lab,
        label="Laboratory",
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
        f"{sample_id}: Original SWIR-3 Comparison"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_original_swir3.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 2: NORMALIZED SWIR-3 SHAPE
    # ========================================================

    plt.figure(figsize=(14, 7))

    plt.plot(
        swir_wavelengths,
        field_normalized,
        label="Field normalized",
        linewidth=1.5
    )

    plt.plot(
        swir_wavelengths,
        lab_normalized,
        label="Laboratory normalized",
        linewidth=1.5
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Min-max normalized reflectance")

    plt.title(
        f"{sample_id}: Normalized SWIR-3 Shape Comparison"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_normalized_swir3.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 3: DIFFERENCE CURVE
    # ========================================================

    plt.figure(figsize=(14, 6))

    plt.plot(
        wavelengths,
        difference,
        linewidth=1.2
    )

    plt.axhline(0, linestyle="--")

    plt.axvspan(
        SWIR_START,
        SWIR_END,
        alpha=0.15,
        label="SWIR-3"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Field - laboratory reflectance")

    plt.title(
        f"{sample_id}: Field-Lab Difference"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{sample_id}_difference.png",
        dpi=300
    )

    plt.close()

    return (
        result,
        details,
        field_above_one_regions + lab_above_one_regions
    )


# ============================================================
# 13. MAIN INVESTIGATION
# ============================================================

def main():

    print("\nBAJOCA FIELD-LAB CALIBRATION INVESTIGATION")
    print("=" * 70)

    print("\nScanning Bajoca field spectra...")
    field_files = find_bajoca_files(FIELD_ROOT)

    print(f"Field files found: {len(field_files)}")

    print("\nScanning Bajoca laboratory spectra...")
    lab_files = find_bajoca_files(LAB_ROOT)

    print(f"Laboratory files found: {len(lab_files)}")

    # --------------------------------------------------------
    # A. AUDIT ALL FILE HEADERS
    # --------------------------------------------------------

    header_results = []
    all_field_data = {}

    print("\nAUDITING FIELD FILES")

    for path in field_files:

        try:

            result, data = audit_file(path, "Field")

            header_results.append(result)

            all_field_data[path.name] = data

        except Exception as error:

            print(f"Field audit error: {path.name}: {error}")

    print("\nAUDITING LABORATORY FILES")

    for path in lab_files:

        try:

            result, data = audit_file(path, "Laboratory")

            header_results.append(result)

        except Exception as error:

            print(f"Lab audit error: {path.name}: {error}")

    header_df = pd.DataFrame(header_results)

    header_df.to_csv(
        OUTPUT_ROOT / "bajoca_file_header_audit.csv",
        index=False
    )

    header_df.to_excel(
        OUTPUT_ROOT / "bajoca_file_header_audit.xlsx",
        index=False
    )

    # Save readable header metadata separately.
    metadata_rows = []

    for result in header_results:

        if result["metadata_header_text"]:

            metadata_rows.append({

                "dataset": result["dataset"],

                "filename": result["filename"],

                "instrument_identification": (
                    result["instrument_identification"]
                ),

                "metadata_header_text": (
                    result["metadata_header_text"]
                ),

            })

    pd.DataFrame(metadata_rows).to_csv(
        OUTPUT_ROOT / "bajoca_extracted_metadata.csv",
        index=False
    )

    # --------------------------------------------------------
    # B. SUMMARIZE FIELD SPECTRAL QUALITY
    # --------------------------------------------------------

    field_quality = []

    all_regions = []

    for path in field_files:

        try:

            data = read_spectrum(path)

            wavelengths = data["wavelengths"]
            values = data["reflectance"]

            stats = calculate_statistics(
                wavelengths,
                values
            )

            stats["filename"] = path.name

            field_quality.append(stats)

            regions = find_above_one_regions(
                wavelengths,
                values,
                path.name
            )

            all_regions.extend(regions)

        except Exception as error:

            print(f"Field quality error: {path.name}: {error}")

    field_quality_df = pd.DataFrame(field_quality)

    field_quality_df.to_csv(
        OUTPUT_ROOT / "bajoca_field_quality_summary.csv",
        index=False
    )

    pd.DataFrame(all_regions).to_csv(
        OUTPUT_ROOT / "bajoca_field_above_one_regions.csv",
        index=False
    )

    # --------------------------------------------------------
    # C. MATCH FIELD AND LABORATORY FILES
    # --------------------------------------------------------

    field_lookup = {
        normalized_sample_id(path.name): path
        for path in field_files
    }

    lab_lookup = {
        normalized_sample_id(path.name): path
        for path in lab_files
    }

    common_ids = sorted(
        set(field_lookup) & set(lab_lookup)
    )

    print("\nFIELD-LAB MATCHING")
    print("-" * 70)

    print(f"Matched sample pairs: {len(common_ids)}")

    pair_results = []
    pair_details = []
    pair_regions = []

    for sample_id in common_ids:

        field_path = field_lookup[sample_id]
        lab_path = lab_lookup[sample_id]

        print(f"\nComparing: {sample_id}")

        try:

            result, details, regions = process_pair(
                sample_id,
                field_path,
                lab_path
            )

            pair_results.append(result)

            pair_details.append(details)

            pair_regions.extend(regions)

        except Exception as error:

            print(f"Comparison failed: {error}")

    # --------------------------------------------------------
    # D. SAVE ALL PAIRED RESULTS
    # --------------------------------------------------------

    pair_df = pd.DataFrame(pair_results)

    pair_df.to_csv(
        OUTPUT_ROOT / "bajoca_all_field_lab_pairs.csv",
        index=False
    )

    pair_df.to_excel(
        OUTPUT_ROOT / "bajoca_all_field_lab_pairs.xlsx",
        index=False
    )

    pd.DataFrame(pair_regions).to_csv(
        OUTPUT_ROOT / "bajoca_pair_above_one_regions.csv",
        index=False
    )

    if pair_details:

        combined_details = pd.concat(
            pair_details,
            ignore_index=True
        )

        combined_details.to_csv(
            OUTPUT_ROOT / "bajoca_all_pair_wavelength_differences.csv",
            index=False
        )

    # --------------------------------------------------------
    # E. SUMMARY OF UNMATCHED FILES
    # --------------------------------------------------------

    unmatched = []

    for sample_id, path in field_lookup.items():

        if sample_id not in lab_lookup:

            unmatched.append({

                "sample_id": sample_id,

                "dataset": "Field",

                "filename": path.name,

            })

    for sample_id, path in lab_lookup.items():

        if sample_id not in field_lookup:

            unmatched.append({

                "sample_id": sample_id,

                "dataset": "Laboratory",

                "filename": path.name,

            })

    pd.DataFrame(unmatched).to_csv(
        OUTPUT_ROOT / "bajoca_unmatched_files.csv",
        index=False
    )

    # --------------------------------------------------------
    # F. PLOT MAXIMUM REFLECTANCE FOR ALL FIELD FILES
    # --------------------------------------------------------

    if len(field_quality_df) > 0:

        plot_df = field_quality_df.sort_values(
            "maximum_reflectance",
            ascending=False
        )

        plt.figure(figsize=(15, 7))

        plt.bar(
            plot_df["filename"],
            plot_df["maximum_reflectance"]
        )

        plt.axhline(
            1.0,
            linestyle="--",
            label="Reflectance = 1.0"
        )

        plt.xticks(rotation=90)

        plt.ylabel("Maximum reflectance")

        plt.title(
            "Bajoca Field Spectra: Maximum Reflectance"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / "all_bajoca_field_maximum_reflectance.png",
            dpi=300
        )

        plt.close()

    # --------------------------------------------------------
    # G. FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INVESTIGATION COMPLETED")
    print("=" * 70)

    print(f"Field files: {len(field_files)}")

    print(f"Laboratory files: {len(lab_files)}")

    print(f"Matched pairs: {len(pair_results)}")

    if len(field_quality_df) > 0:

        above_one_files = int(
            (field_quality_df["measurements_above_1"] > 0).sum()
        )

        print(
            f"Field files with measurements above 1: "
            f"{above_one_files}"
        )

    if len(pair_df) > 0:

        print(
            "\nField-laboratory pair summary:"
        )

        print(
            pair_df[
                [
                    "sample_id",
                    "field_swir3_maximum",
                    "lab_swir3_maximum",
                    "field_swir3_above_1",
                    "lab_swir3_above_1",
                ]
            ].to_string(index=False)
        )

    print(f"\nOutput directory:\n{OUTPUT_ROOT}")

    print("\nOriginal spectral data was not modified.")

    print(
        "\nIMPORTANT: Header inspection can identify recorded "
        "metadata, but cannot independently verify that the "
        "instrument was calibrated correctly."
    )


if __name__ == "__main__":
    main()
