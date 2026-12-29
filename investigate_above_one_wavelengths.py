
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

FIELD_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Field spectra"
    / "Raw"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "above_one_investigation"
)

PLOT_DIR = OUTPUT_ROOT / "plots"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

THRESHOLDS = [1.0, 1.2, 1.5]

REGIONS = {
    "Visible_NIR": (350, 700),
    "SWIR_1": (700, 1300),
    "SWIR_2": (1300, 1800),
    "SWIR_3": (1800, 2500),
}

BIN_WIDTH_NM = 10


# ============================================================
# READ SPECTRAL FILE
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
                # Ignore headers and non-numeric lines.
                continue

            if np.isfinite(wavelength) and np.isfinite(value):
                wavelengths.append(wavelength)
                reflectance.append(value)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:
        raise ValueError("No valid spectral measurements found.")

    if len(wavelengths) != len(reflectance):
        raise ValueError("Wavelength and reflectance lengths differ.")

    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    return wavelengths, reflectance


# ============================================================
# FIND CONTIGUOUS ABOVE-THRESHOLD REGIONS
# ============================================================

def find_clusters(wavelengths, mask):

    indices = np.where(mask)[0]

    if len(indices) == 0:
        return []

    clusters = []

    start = indices[0]
    previous = indices[0]

    for current in indices[1:]:

        # A new cluster begins when indices are not consecutive.
        if current != previous + 1:

            clusters.append(
                (
                    wavelengths[start],
                    wavelengths[previous],
                    previous - start + 1
                )
            )

            start = current

        previous = current

    clusters.append(
        (
            wavelengths[start],
            wavelengths[previous],
            previous - start + 1
        )
    )

    return clusters


# ============================================================
# PROCESS ONE SPECTRUM
# ============================================================

def investigate_file(file_path, category):

    wavelengths, reflectance = read_spectrum(file_path)

    above_one = reflectance > 1.0
    above_12 = reflectance > 1.2
    above_15 = reflectance > 1.5

    clusters = find_clusters(wavelengths, above_one)

    if np.any(above_one):

        affected_wavelengths = wavelengths[above_one]
        peak_index = np.argmax(reflectance)

        affected_min = affected_wavelengths.min()
        affected_max = affected_wavelengths.max()

        longest_cluster = max(
            clusters,
            key=lambda item: item[2]
        )

        longest_cluster_start = longest_cluster[0]
        longest_cluster_end = longest_cluster[1]
        longest_cluster_bands = longest_cluster[2]

    else:

        affected_min = np.nan
        affected_max = np.nan

        peak_index = np.argmax(reflectance)

        longest_cluster_start = np.nan
        longest_cluster_end = np.nan
        longest_cluster_bands = 0

    result = {

        "filename": file_path.name,

        "category": category,

        "total_bands": len(wavelengths),

        "count_above_1": int(np.sum(above_one)),

        "count_above_1_2": int(np.sum(above_12)),

        "count_above_1_5": int(np.sum(above_15)),

        "percentage_above_1": (
            np.sum(above_one) / len(reflectance) * 100
        ),

        "minimum_affected_wavelength_nm": affected_min,

        "maximum_affected_wavelength_nm": affected_max,

        "number_of_clusters_above_1": len(clusters),

        "longest_cluster_start_nm": longest_cluster_start,

        "longest_cluster_end_nm": longest_cluster_end,

        "longest_cluster_bands": longest_cluster_bands,

        "peak_reflectance": float(reflectance[peak_index]),

        "peak_wavelength_nm": float(wavelengths[peak_index]),

    }

    # Detailed wavelength-level records.
    wavelength_records = []

    for wavelength, value in zip(wavelengths, reflectance):

        wavelength_records.append({

            "filename": file_path.name,

            "category": category,

            "wavelength_nm": wavelength,

            "reflectance": value,

            "above_1": value > 1.0,

            "above_1_2": value > 1.2,

            "above_1_5": value > 1.5,

        })

    # Cluster-level records.
    cluster_records = []

    for number, cluster in enumerate(clusters, start=1):

        cluster_records.append({

            "filename": file_path.name,

            "category": category,

            "cluster_number": number,

            "start_wavelength_nm": cluster[0],

            "end_wavelength_nm": cluster[1],

            "number_of_bands": cluster[2],

        })

    return result, wavelength_records, cluster_records


# ============================================================
# MAIN INVESTIGATION
# ============================================================

def main():

    print("\nABOVE-ONE REFLECTANCE INVESTIGATION")
    print("=" * 60)

    if not FIELD_ROOT.exists():

        raise FileNotFoundError(
            f"Field spectra directory not found:\n{FIELD_ROOT}"
        )

    file_results = []
    wavelength_results = []
    cluster_results = []

    errors = []

    for category in ["L", "TA"]:

        category_folder = FIELD_ROOT / category

        if not category_folder.exists():
            print(f"WARNING: Missing folder: {category_folder}")
            continue

        files = sorted(category_folder.glob("*.txt"))

        print(f"\nProcessing {category}: {len(files)} files")

        for file_path in files:

            try:

                file_result, wavelength_records, cluster_records = (
                    investigate_file(file_path, category)
                )

                file_results.append(file_result)

                wavelength_results.extend(wavelength_records)

                cluster_results.extend(cluster_records)

                print(
                    f"  {file_path.name}: "
                    f"{file_result['count_above_1']} bands > 1.0"
                )

            except Exception as error:

                errors.append({

                    "filename": file_path.name,

                    "category": category,

                    "error": str(error),

                })

                print(f"  ERROR: {file_path.name}: {error}")

    # ========================================================
    # CREATE DATAFRAMES
    # ========================================================

    file_df = pd.DataFrame(file_results)

    wavelength_df = pd.DataFrame(wavelength_results)

    cluster_df = pd.DataFrame(cluster_results)

    error_df = pd.DataFrame(errors)

    # ========================================================
    # SAVE PER-FILE SUMMARY
    # ========================================================

    file_df.to_csv(
        OUTPUT_ROOT / "above_one_file_summary.csv",
        index=False
    )

    # ========================================================
    # SAVE ALL WAVELENGTH MEASUREMENTS
    # ========================================================

    wavelength_df.to_csv(
        OUTPUT_ROOT / "above_one_wavelength_details.csv",
        index=False
    )

    # ========================================================
    # SAVE CLUSTER DETAILS
    # ========================================================

    cluster_df.to_csv(
        OUTPUT_ROOT / "above_one_clusters.csv",
        index=False
    )

    # ========================================================
    # WAVELENGTH-LEVEL SUMMARY
    # ========================================================

    if not wavelength_df.empty:

        wavelength_summary = (
            wavelength_df
            .groupby("wavelength_nm")
            .agg(
                total_measurements=("reflectance", "count"),

                measurements_above_1=("above_1", "sum"),

                measurements_above_1_2=("above_1_2", "sum"),

                measurements_above_1_5=("above_1_5", "sum"),

                mean_reflectance=("reflectance", "mean"),

                maximum_reflectance=("reflectance", "max"),

            )
            .reset_index()
        )

        wavelength_summary.to_csv(
            OUTPUT_ROOT / "above_one_wavelength_summary.csv",
            index=False
        )

    # ========================================================
    # L vs TA CATEGORY SUMMARY
    # ========================================================

    if not file_df.empty:

        category_summary = (
            file_df
            .groupby("category")
            .agg(

                total_files=("filename", "count"),

                files_with_above_1=("count_above_1",
                                    lambda x: (x > 0).sum()),

                total_bands_above_1=("count_above_1", "sum"),

                total_bands_above_1_2=("count_above_1_2", "sum"),

                total_bands_above_1_5=("count_above_1_5", "sum"),

                average_peak_reflectance=("peak_reflectance", "mean"),

                maximum_peak_reflectance=("peak_reflectance", "max"),

            )
            .reset_index()
        )

        category_summary.to_csv(
            OUTPUT_ROOT / "above_one_category_summary.csv",
            index=False
        )

    # ========================================================
    # SPECTRAL REGION SUMMARY
    # ========================================================

    if not wavelength_df.empty:

        region_records = []

        for region_name, (lower, upper) in REGIONS.items():

            region_data = wavelength_df[
                (wavelength_df["wavelength_nm"] >= lower)
                & (wavelength_df["wavelength_nm"] < upper)
            ]

            for category in ["L", "TA"]:

                subset = region_data[
                    region_data["category"] == category
                ]

                region_records.append({

                    "region": region_name,

                    "category": category,

                    "lower_wavelength_nm": lower,

                    "upper_wavelength_nm": upper,

                    "total_measurements": len(subset),

                    "measurements_above_1": int(
                        subset["above_1"].sum()
                    ),

                    "measurements_above_1_2": int(
                        subset["above_1_2"].sum()
                    ),

                    "measurements_above_1_5": int(
                        subset["above_1_5"].sum()
                    ),

                    "percentage_above_1": (
                        subset["above_1"].mean() * 100
                        if len(subset) else 0
                    ),

                })

        region_df = pd.DataFrame(region_records)

        region_df.to_csv(
            OUTPUT_ROOT / "above_one_region_summary.csv",
            index=False
        )

    # ========================================================
    # 10 NM WAVELENGTH BIN SUMMARY
    # ========================================================

    if not wavelength_df.empty:

        wavelength_df["wavelength_bin_nm"] = (
            np.floor(
                wavelength_df["wavelength_nm"] / BIN_WIDTH_NM
            ) * BIN_WIDTH_NM
        )

        bin_summary = (
            wavelength_df
            .groupby(["category", "wavelength_bin_nm"])
            .agg(

                total_measurements=("reflectance", "count"),

                measurements_above_1=("above_1", "sum"),

                measurements_above_1_2=("above_1_2", "sum"),

                measurements_above_1_5=("above_1_5", "sum"),

            )
            .reset_index()
        )

        bin_summary.to_csv(
            OUTPUT_ROOT / "above_one_10nm_bin_summary.csv",
            index=False
        )

    # ========================================================
    # PLOT 1: ABOVE-ONE MEASUREMENTS BY WAVELENGTH
    # ========================================================

    if not wavelength_df.empty:

        plot_data = (
            wavelength_df
            .groupby(["wavelength_nm", "category"])["above_1"]
            .sum()
            .reset_index()
        )

        plt.figure(figsize=(14, 6))

        for category in ["L", "TA"]:

            subset = plot_data[
                plot_data["category"] == category
            ]

            plt.plot(
                subset["wavelength_nm"],
                subset["above_1"],
                label=category
            )

        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Number of measurements above 1.0")
        plt.title("Above-One Reflectance Measurements by Wavelength")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / "above_one_by_wavelength.png",
            dpi=300
        )

        plt.close()

    # ========================================================
    # PLOT 2: REFLECTANCE DISTRIBUTION
    # ========================================================

    if not wavelength_df.empty:

        plt.figure(figsize=(10, 6))

        for category in ["L", "TA"]:

            subset = wavelength_df[
                wavelength_df["category"] == category
            ]

            plt.hist(
                subset["reflectance"],
                bins=100,
                alpha=0.5,
                label=category
            )

        plt.axvline(
            1.0,
            linestyle="--",
            label="Reflectance = 1.0"
        )

        plt.xlabel("Reflectance")
        plt.ylabel("Measurement count")
        plt.title("Field Reflectance Distribution")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / "reflectance_distribution.png",
            dpi=300
        )

        plt.close()

    # ========================================================
    # PLOT 3: 10 NM BIN COMPARISON
    # ========================================================

    if not wavelength_df.empty:

        plt.figure(figsize=(14, 6))

        for category in ["L", "TA"]:

            subset = bin_summary[
                bin_summary["category"] == category
            ]

            plt.plot(
                subset["wavelength_bin_nm"],
                subset["measurements_above_1"],
                marker="o",
                label=category
            )

        plt.xlabel("Wavelength bin (nm)")
        plt.ylabel("Measurements above 1.0")
        plt.title("Above-One Measurements in 10 nm Wavelength Bins")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / "above_one_10nm_bins.png",
            dpi=300
        )

        plt.close()

    # ========================================================
    # SAVE ERRORS
    # ========================================================

    error_df.to_csv(
        OUTPUT_ROOT / "investigation_errors.csv",
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("INVESTIGATION COMPLETED")
    print("=" * 60)

    print(f"Successfully processed files: {len(file_df)}")
    print(f"Files with errors: {len(error_df)}")

    if not file_df.empty:

        print("\nCATEGORY SUMMARY")

        print(
            file_df.groupby("category").agg(
                files=("filename", "count"),
                files_above_1=("count_above_1",
                               lambda x: (x > 0).sum()),
                total_above_1=("count_above_1", "sum"),
                total_above_1_2=("count_above_1_2", "sum"),
                total_above_1_5=("count_above_1_5", "sum"),
            )
        )

        print("\nTOP 10 FILES BY ABOVE-ONE COUNT")

        print(
            file_df.sort_values(
                "count_above_1",
                ascending=False
            )[
                [
                    "filename",
                    "category",
                    "count_above_1",
                    "peak_reflectance",
                    "peak_wavelength_nm",
                    "number_of_clusters_above_1",
                ]
            ].head(10).to_string(index=False)
        )

    print(f"\nOutput directory:\n{OUTPUT_ROOT}")

    print("\nNo raw spectral values were modified or clipped.")


if __name__ == "__main__":
    main()
