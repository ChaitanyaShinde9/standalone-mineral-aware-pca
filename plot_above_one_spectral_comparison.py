
from pathlib import Path

import numpy as np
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
    / "spectral_curve_comparison"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# SPECTRA TO INVESTIGATE
# ============================================================

SELECTED_FILES = [
    ("TA", "TA.LP.BJ.472.2f.asd.txt"),
    ("TA", "TA.LP.BJ.472.3f.asd.txt"),
]


# ============================================================
# READ SPECTRUM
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
                continue

            if np.isfinite(wavelength) and np.isfinite(value):

                wavelengths.append(wavelength)
                reflectance.append(value)

    wavelengths = np.asarray(wavelengths)
    reflectance = np.asarray(reflectance)

    order = np.argsort(wavelengths)

    return wavelengths[order], reflectance[order]


# ============================================================
# AUTOMATIC FILE SELECTION
# ============================================================

def find_reference_spectra():

    selected = []

    # Lithium with above-one measurements
    lithium_files = sorted(
        (FIELD_ROOT / "L").glob("*.txt")
    )

    for file_path in lithium_files:

        wavelengths, values = read_spectrum(file_path)

        if np.any(values > 1.0):

            selected.append(("L", file_path, "Lithium with >1"))

            break

    # Lithium without above-one measurements
    for file_path in lithium_files:

        wavelengths, values = read_spectrum(file_path)

        if not np.any(values > 1.0):

            selected.append(("L", file_path, "Lithium without >1"))

            break

    # TA without above-one measurements
    ta_files = sorted(
        (FIELD_ROOT / "TA").glob("*.txt")
    )

    for file_path in ta_files:

        wavelengths, values = read_spectrum(file_path)

        if not np.any(values > 1.0):

            selected.append(("TA", file_path, "TA without >1"))

            break

    return selected


# ============================================================
# LOAD ALL SELECTED SPECTRA
# ============================================================

def main():

    print("\nSPECTRAL CURVE COMPARISON")
    print("=" * 60)

    spectra = []

    # Load the two known TA spectra
    for category, filename in SELECTED_FILES:

        file_path = FIELD_ROOT / category / filename

        if not file_path.exists():

            print(f"WARNING: File not found: {file_path}")

            continue

        wavelengths, values = read_spectrum(file_path)

        spectra.append(
            (category, file_path, filename, wavelengths, values)
        )

    # Load three reference spectra
    for category, file_path, description in find_reference_spectra():

        wavelengths, values = read_spectrum(file_path)

        spectra.append(
            (category, file_path, description, wavelengths, values)
        )

    if not spectra:

        raise RuntimeError("No spectra were loaded.")

    # ========================================================
    # PRINT SPECTRAL STATISTICS
    # ========================================================

    print("\nSELECTED SPECTRA")
    print("-" * 60)

    for category, file_path, label, wavelengths, values in spectra:

        affected = values > 1.0

        print(f"\nFile: {file_path.name}")
        print(f"Category: {category}")
        print(f"Number of bands: {len(values)}")
        print(f"Minimum reflectance: {values.min():.5f}")
        print(f"Maximum reflectance: {values.max():.5f}")
        print(f"Mean reflectance: {values.mean():.5f}")
        print(f"Bands above 1.0: {np.sum(affected)}")

        if np.any(affected):

            print(
                "Above-one wavelength range: "
                f"{wavelengths[affected].min():.0f}–"
                f"{wavelengths[affected].max():.0f} nm"
            )

    # ========================================================
    # PLOT 1: FULL SPECTRAL CURVES
    # ========================================================

    plt.figure(figsize=(15, 7))

    for category, file_path, label, wavelengths, values in spectra:

        plt.plot(
            wavelengths,
            values,
            label=f"{category}: {file_path.name}",
            linewidth=1.2
        )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")
    plt.title("Full Field Spectral Curve Comparison")

    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / "full_spectral_comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 2: SWIR-3 REGION
    # ========================================================

    plt.figure(figsize=(15, 7))

    for category, file_path, label, wavelengths, values in spectra:

        mask = (
            (wavelengths >= 1800)
            & (wavelengths <= 2000)
        )

        plt.plot(
            wavelengths[mask],
            values[mask],
            label=f"{category}: {file_path.name}",
            linewidth=1.5
        )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")
    plt.title("Detailed Comparison: 1800–2000 nm")

    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / "swir3_detailed_comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 3: ABOVE-ONE REGIONS ONLY
    # ========================================================

    plt.figure(figsize=(15, 7))

    for category, file_path, label, wavelengths, values in spectra:

        mask = (
            (values > 1.0)
            & (wavelengths >= 1800)
            & (wavelengths <= 2000)
        )

        if np.any(mask):

            plt.scatter(
                wavelengths[mask],
                values[mask],
                label=f"{category}: {file_path.name}",
                s=12
            )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Reflectance = 1.0"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")
    plt.title("Measurements Above 1.0 in SWIR-3")

    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / "above_one_points_swir3.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # SAVE SELECTED SPECTRA AS CSV
    # ========================================================

    import pandas as pd

    records = []

    for category, file_path, label, wavelengths, values in spectra:

        for wavelength, value in zip(wavelengths, values):

            records.append({

                "filename": file_path.name,

                "category": category,

                "wavelength_nm": wavelength,

                "reflectance": value,

                "above_one": value > 1.0

            })

    comparison_df = pd.DataFrame(records)

    comparison_df.to_csv(
        OUTPUT_ROOT / "selected_spectra_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("COMPARISON COMPLETED")
    print("=" * 60)

    print(f"Spectra plotted: {len(spectra)}")
    print(f"Output directory: {OUTPUT_ROOT}")

    print("\nGenerated files:")
    print("1. full_spectral_comparison.png")
    print("2. swir3_detailed_comparison.png")
    print("3. above_one_points_swir3.png")
    print("4. selected_spectra_comparison.csv")


if __name__ == "__main__":
    main()
