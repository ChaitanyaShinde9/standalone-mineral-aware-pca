
from pathlib import Path
from collections import defaultdict
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE_ROOT = (
    PROJECT_ROOT / "data" / "lithium_spectra" / "Database"
)

FIELD_ROOT = DATABASE_ROOT / "Field spectra" / "Raw" / "TA"
LAB_ROOT = DATABASE_ROOT / "Lab spectra" / "Raw spectra" / "TA"

OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "bajoca_swir3_peak_consistency"
)

PLOT_DIR = OUTPUT_ROOT / "plots"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SWIR_START = 1800
SWIR_END = 2000

PEAK_REGION_START = 1850
PEAK_REGION_END = 1900

THRESHOLD = 1.0


# ============================================================
# 2. READ SPECTRAL FILE
# ============================================================

def read_spectrum(path):

    wavelengths = []
    reflectance = []

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            parts = re.split(
                r"[\s,;]+",
                line.strip()
            )

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0])
                value = float(parts[1])
            except ValueError:
                continue

            if not (
                np.isfinite(wavelength)
                and np.isfinite(value)
            ):
                continue

            wavelengths.append(wavelength)
            reflectance.append(value)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:
        raise ValueError("No numeric measurements found.")

    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    if len(np.unique(wavelengths)) != len(wavelengths):
        raise ValueError("Duplicate wavelengths found.")

    return wavelengths, reflectance


# ============================================================
# 3. IDENTIFY BAJOCA FILES
# ============================================================

def find_bajoca_files(folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder does not exist: {folder}"
        )

    return sorted([
        path for path in folder.glob("*.txt")
        if ".BJ." in path.name.upper()
    ])


# ============================================================
# 4. NORMALIZE SAMPLE IDENTIFIERS
# ============================================================

def normalized_sample_id(filename):

    name = filename.lower()

    if name.endswith(".txt"):
        name = name[:-4]

    for extension in [".asd", ".sr"]:
        if name.endswith(extension):
            name = name[:-len(extension)]

    # Field files may have a final f:
    # TA.LP.BJ.472.2f -> TA.LP.BJ.472.2
    if name.endswith("f"):
        name = name[:-1]

    return name


# ============================================================
# 5. FIND CONTIGUOUS REGIONS ABOVE THRESHOLD
# ============================================================

def count_contiguous_regions(values, threshold):

    mask = values > threshold

    indices = np.where(mask)[0]

    if len(indices) == 0:
        return 0

    return int(
        1 + np.sum(np.diff(indices) > 1)
    )


# ============================================================
# 6. ANALYZE ONE SPECTRUM
# ============================================================

def analyze_spectrum(path, dataset):

    wavelengths, values = read_spectrum(path)

    mask = (
        (wavelengths >= SWIR_START)
        & (wavelengths <= SWIR_END)
    )

    wl = wavelengths[mask]
    y = values[mask]

    if len(wl) == 0:
        raise ValueError("No SWIR-3 measurements found.")

    peak_index = int(np.argmax(y))

    peak_wavelength = float(wl[peak_index])
    peak_value = float(y[peak_index])

    region_mask = (
        (wl >= PEAK_REGION_START)
        & (wl <= PEAK_REGION_END)
    )

    region_values = y[region_mask]
    region_wavelengths = wl[region_mask]

    if len(region_values):
        region_peak_index = int(np.argmax(region_values))
        region_peak_wavelength = float(
            region_wavelengths[region_peak_index]
        )
        region_peak_value = float(
            region_values[region_peak_index]
        )
    else:
        region_peak_wavelength = np.nan
        region_peak_value = np.nan

    result = {

        "dataset": dataset,
        "filename": path.name,
        "sample_id": normalized_sample_id(path.name),

        "swir3_bands": len(y),

        "swir3_mean": float(np.mean(y)),
        "swir3_median": float(np.median(y)),
        "swir3_std": float(np.std(y)),

        "swir3_minimum": float(np.min(y)),
        "swir3_maximum": peak_value,

        "peak_wavelength_nm": peak_wavelength,

        "measurements_above_1": int(
            np.sum(y > THRESHOLD)
        ),

        "percentage_above_1": float(
            np.mean(y > THRESHOLD) * 100
        ),

        "contiguous_regions_above_1": (
            count_contiguous_regions(y, THRESHOLD)
        ),

        "peak_1850_1900_nm": region_peak_wavelength,
        "peak_1850_1900_value": region_peak_value,

        "mean_1850_1900": (
            float(np.mean(region_values))
            if len(region_values) else np.nan
        ),

    }

    profile = pd.DataFrame({

        "wavelength_nm": wl,
        "reflectance": y,

        "above_1": (y > THRESHOLD).astype(int),

        "dataset": dataset,
        "filename": path.name,
        "sample_id": normalized_sample_id(path.name),

    })

    return result, profile


# ============================================================
# 7. SUMMARIZE WAVELENGTH-BY-WAVELENGTH BEHAVIOUR
# ============================================================

def create_wavelength_summary(profile_df):

    summary = (
        profile_df
        .groupby(["dataset", "wavelength_nm"])
        .agg(
            sample_count=("reflectance", "count"),
            mean_reflectance=("reflectance", "mean"),
            median_reflectance=("reflectance", "median"),
            std_reflectance=("reflectance", "std"),
            minimum_reflectance=("reflectance", "min"),
            maximum_reflectance=("reflectance", "max"),
            samples_above_1=("above_1", "sum"),
        )
        .reset_index()
    )

    summary["percentage_samples_above_1"] = (
        summary["samples_above_1"]
        / summary["sample_count"]
        * 100
    )

    return summary


# ============================================================
# 8. MATCH FIELD AND LAB FILES
# ============================================================

def build_lookup(paths):

    lookup = defaultdict(list)

    for path in paths:
        sample_id = normalized_sample_id(path.name)
        lookup[sample_id].append(path)

    return lookup


# ============================================================
# 9. CREATE FIELD/LAB PAIRED SUMMARY
# ============================================================


def create_pair_summary(field_results, lab_results):

    field_lookup = build_lookup([
        Path(row["full_path"])
        for row in field_results
    ])

    lab_lookup = build_lookup([
        Path(row["full_path"])
        for row in lab_results
    ])

    # FIX: Use Path objects as dictionary keys.
    field_by_path = {
        Path(row["full_path"]): row
        for row in field_results
    }

    lab_by_path = {
        Path(row["full_path"]): row
        for row in lab_results
    }

    pairs = []

    common_ids = sorted(
        set(field_lookup) & set(lab_lookup)
    )

    for sample_id in common_ids:

        # Skip ambiguous sample identifiers.
        if (
            len(field_lookup[sample_id]) != 1
            or len(lab_lookup[sample_id]) != 1
        ):
            continue

        field_path = field_lookup[sample_id][0]
        lab_path = lab_lookup[sample_id][0]

        field = field_by_path[field_path]
        lab = lab_by_path[lab_path]

        pairs.append({

            "sample_id": sample_id,

            "field_filename": field["filename"],
            "lab_filename": lab["filename"],

            "field_swir3_maximum": (
                field["swir3_maximum"]
            ),

            "lab_swir3_maximum": (
                lab["swir3_maximum"]
            ),

            "field_peak_wavelength_nm": (
                field["peak_wavelength_nm"]
            ),

            "lab_peak_wavelength_nm": (
                lab["peak_wavelength_nm"]
            ),

            "field_measurements_above_1": (
                field["measurements_above_1"]
            ),

            "lab_measurements_above_1": (
                lab["measurements_above_1"]
            ),

            "field_lab_max_difference": (
                field["swir3_maximum"]
                - lab["swir3_maximum"]
            ),

        })

    return pd.DataFrame(pairs), common_ids


# ============================================================
# 10. PLOT PEAK WAVELENGTH DISTRIBUTION
# ============================================================

def plot_peak_distribution(results_df):

    for dataset in ["Field", "Laboratory"]:

        subset = results_df[
            results_df["dataset"] == dataset
        ]

        if len(subset) == 0:
            continue

        plt.figure(figsize=(11, 6))

        plt.hist(
            subset["peak_wavelength_nm"],
            bins=20
        )

        plt.axvspan(
            PEAK_REGION_START,
            PEAK_REGION_END,
            alpha=0.2,
            label="Investigated region"
        )

        plt.xlabel("Peak wavelength (nm)")
        plt.ylabel("Number of samples")

        plt.title(
            f"Bajoca {dataset}: SWIR-3 Peak Wavelength Distribution"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{dataset.lower()}_peak_distribution.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 11. PLOT MEDIAN SPECTRAL PROFILE
# ============================================================

def plot_median_profiles(profile_df):

    plt.figure(figsize=(14, 7))

    for dataset in ["Field", "Laboratory"]:

        subset = profile_df[
            profile_df["dataset"] == dataset
        ]

        if len(subset) == 0:
            continue

        grouped = (
            subset
            .groupby("wavelength_nm")["reflectance"]
            .median()
        )

        plt.plot(
            grouped.index,
            grouped.values,
            label=f"{dataset} median",
            linewidth=1.7
        )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")

    plt.title("Bajoca SWIR-3: Median Field vs Laboratory Profile")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "field_lab_median_profile.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 12. PLOT FREQUENCY OF VALUES ABOVE 1
# ============================================================

def plot_above_one_frequency(summary):

    plt.figure(figsize=(14, 7))

    for dataset in ["Field", "Laboratory"]:

        subset = summary[
            summary["dataset"] == dataset
        ]

        if len(subset) == 0:
            continue

        plt.plot(
            subset["wavelength_nm"],
            subset["percentage_samples_above_1"],
            label=dataset,
            linewidth=1.7
        )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Samples above 1 (%)")

    plt.title(
        "Bajoca SWIR-3: Frequency of Reflectance Above 1"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "above_one_frequency_by_wavelength.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 13. TERMINAL REPORT
# ============================================================

def print_terminal_report(results_df, profile_df, pair_df,
                          errors, ambiguous_ids):

    print("\n" + "=" * 75)
    print("BAJOCA SWIR-3 PEAK CONSISTENCY REPORT")
    print("=" * 75)

    for dataset in ["Field", "Laboratory"]:

        subset = results_df[
            results_df["dataset"] == dataset
        ]

        if len(subset) == 0:
            continue

        print(f"\n{dataset.upper()} SPECTRA")
        print("-" * 55)

        print(f"Files analyzed: {len(subset)}")

        print(
            "Files with reflectance above 1:",
            int((subset["measurements_above_1"] > 0).sum())
        )

        print(
            "Total measurements above 1:",
            int(subset["measurements_above_1"].sum())
        )

        print(
            "Average SWIR-3 reflectance:",
            round(subset["swir3_mean"].mean(), 4)
        )

        print(
            "Average maximum reflectance:",
            round(subset["swir3_maximum"].mean(), 4)
        )

        print(
            "Average peak wavelength:",
            round(subset["peak_wavelength_nm"].mean(), 2),
            "nm"
        )

        print(
            "Samples peaking between 1850 and 1900 nm:",
            int(
                subset["peak_wavelength_nm"]
                .between(1850, 1900)
                .sum()
            )
        )

        print("\nTop 5 samples by maximum reflectance:")

        top = subset.nlargest(
            5,
            "swir3_maximum"
        )

        print(
            top[
                [
                    "filename",
                    "swir3_maximum",
                    "peak_wavelength_nm",
                    "measurements_above_1",
                ]
            ].to_string(index=False)
        )

    print("\nFIELD-LAB MATCHING")
    print("-" * 55)

    print(f"Unambiguous matched pairs: {len(pair_df)}")

    if len(pair_df):

        print(
            "Pairs where field maximum exceeds lab maximum:",
            int(
                (
                    pair_df["field_swir3_maximum"]
                    > pair_df["lab_swir3_maximum"]
                ).sum()
            )
        )

        print(
            "Pairs with field values above 1:",
            int(
                (
                    pair_df["field_measurements_above_1"] > 0
                ).sum()
            )
        )

        print(
            "Pairs with lab values above 1:",
            int(
                (
                    pair_df["lab_measurements_above_1"] > 0
                ).sum()
            )
        )

        print("\nLargest field-lab maximum differences:")

        print(
            pair_df.nlargest(
                5,
                "field_lab_max_difference"
            )[
                [
                    "sample_id",
                    "field_swir3_maximum",
                    "lab_swir3_maximum",
                    "field_lab_max_difference",
                ]
            ].to_string(index=False)
        )

    # Wavelengths with highest proportion of field samples above 1.
    field_profile = profile_df[
        profile_df["dataset"] == "Field"
    ]

    if len(field_profile):

        wavelength_summary = (
            field_profile
            .groupby("wavelength_nm")
            .agg(
                samples=("reflectance", "count"),
                above_one=("above_1", "sum"),
                median_reflectance=("reflectance", "median")
            )
        )

        wavelength_summary["percentage_above_one"] = (
            wavelength_summary["above_one"]
            / wavelength_summary["samples"]
            * 100
        )

        print("\nTOP 10 WAVELENGTHS BY FIELD ABOVE-1 FREQUENCY")

        print(
            wavelength_summary
            .sort_values(
                "percentage_above_one",
                ascending=False
            )
            .head(10)
            .round(3)
            .to_string()
        )

    print("\nDATA QUALITY")
    print("-" * 55)

    print(f"Files with processing errors: {len(errors)}")
    print(f"Ambiguous sample IDs skipped during pairing: {len(ambiguous_ids)}")

    if errors:
        print("\nFirst 10 errors:")
        for error in errors[:10]:
            print("-", error)

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_ROOT)

    print("\nOriginal spectra were not modified.")
    print("=" * 75)


# ============================================================
# 14. MAIN
# ============================================================

def main():

    print("\nBAJOCA SWIR-3 PEAK CONSISTENCY INVESTIGATION")
    print("=" * 75)

    field_files = find_bajoca_files(FIELD_ROOT)
    lab_files = find_bajoca_files(LAB_ROOT)

    print(f"Field files found: {len(field_files)}")
    print(f"Laboratory files found: {len(lab_files)}")

    all_results = []
    all_profiles = []
    errors = []

    field_results = []
    lab_results = []

    # --------------------------------------------------------
    # FIELD FILES
    # --------------------------------------------------------

    for path in field_files:

        try:

            result, profile = analyze_spectrum(
                path,
                "Field"
            )

            result["full_path"] = str(path)

            field_results.append(result)
            all_results.append(result)
            all_profiles.append(profile)

        except Exception as error:

            errors.append(
                f"Field {path.name}: {error}"
            )

    # --------------------------------------------------------
    # LAB FILES
    # --------------------------------------------------------

    for path in lab_files:

        try:

            result, profile = analyze_spectrum(
                path,
                "Laboratory"
            )

            result["full_path"] = str(path)

            lab_results.append(result)
            all_results.append(result)
            all_profiles.append(profile)

        except Exception as error:

            errors.append(
                f"Laboratory {path.name}: {error}"
            )

    results_df = pd.DataFrame(all_results)

    if results_df.empty:
        raise RuntimeError("No spectra were successfully analyzed.")

    profile_df = pd.concat(
        all_profiles,
        ignore_index=True
    )

    # --------------------------------------------------------
    # SAVE PER-FILE RESULTS
    # --------------------------------------------------------

    results_df.drop(
        columns=["full_path"],
        errors="ignore"
    ).to_csv(
        OUTPUT_ROOT / "bajoca_swir3_per_file_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAVE WAVELENGTH SUMMARY
    # --------------------------------------------------------

    wavelength_summary = create_wavelength_summary(
        profile_df
    )

    wavelength_summary.to_csv(
        OUTPUT_ROOT / "bajoca_swir3_wavelength_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # FIELD-LAB PAIRING
    # --------------------------------------------------------

    field_lookup = build_lookup([
        Path(row["full_path"])
        for row in field_results
    ])

    lab_lookup = build_lookup([
        Path(row["full_path"])
        for row in lab_results
    ])

    ambiguous_ids = [
        sample_id
        for sample_id, paths in field_lookup.items()
        if len(paths) > 1
    ]

    ambiguous_ids += [
        sample_id
        for sample_id, paths in lab_lookup.items()
        if len(paths) > 1
    ]

    pair_df, common_ids = create_pair_summary(
        field_results,
        lab_results
    )

    pair_df.to_csv(
        OUTPUT_ROOT / "bajoca_swir3_field_lab_pairs.csv",
        index=False
    )

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    plot_peak_distribution(results_df)

    plot_median_profiles(profile_df)

    plot_above_one_frequency(wavelength_summary)

    # --------------------------------------------------------
    # TERMINAL SUMMARY
    # --------------------------------------------------------

    print_terminal_report(
        results_df,
        profile_df,
        pair_df,
        errors,
        ambiguous_ids
    )


if __name__ == "__main__":
    main()
