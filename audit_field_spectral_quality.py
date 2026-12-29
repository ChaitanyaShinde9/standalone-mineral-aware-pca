
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = (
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
    / "field_spectral_quality"
)

PLOT_DIR = OUTPUT_ROOT / "plots"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPECTED WAVELENGTH INFORMATION
# ============================================================

EXPECTED_MIN_WAVELENGTH = 350
EXPECTED_MAX_WAVELENGTH = 2500
EXPECTED_BANDS = 2151

WAVELENGTH_TOLERANCE = 0.01


# ============================================================
# FIND SPECTRAL FILES
# ============================================================

def find_spectral_files():

    files = []

    for category in ["L", "TA"]:

        folder = DATA_ROOT / category

        if not folder.exists():
            print(f"WARNING: Folder not found: {folder}")
            continue

        for file in folder.rglob("*"):

            if not file.is_file():
                continue

            name = file.name.lower()

            if name.endswith((".asd.txt", ".txt", ".asd", ".sr")):
                files.append((category, file))

    return sorted(
        files,
        key=lambda item: str(item[1]).lower()
    )


# ============================================================
# READ SPECTRUM
# ============================================================

def read_spectrum(file_path):
    """
    Read wavelength and reflectance from a raw spectrum file.

    The parser searches for rows containing at least two
    numeric values. The first two numeric columns are treated
    as wavelength and reflectance.
    """

    wavelengths = []
    reflectance = []

    invalid_rows = 0
    numeric_rows = 0

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            # Support tabs, spaces and commas as separators.
            parts = line.replace(",", " ").split()

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0])
                value = float(parts[1])

                numeric_rows += 1

                wavelengths.append(wavelength)
                reflectance.append(value)

            except ValueError:

                # Header and text rows are ignored.
                if any(char.isdigit() for char in line):
                    invalid_rows += 1

                continue

    wavelengths = np.asarray(
        wavelengths,
        dtype=float
    )

    reflectance = np.asarray(
        reflectance,
        dtype=float
    )

    if len(wavelengths) == 0:
        raise ValueError("No numeric spectral measurements found.")

    return wavelengths, reflectance, invalid_rows, numeric_rows


# ============================================================
# CHECK WAVELENGTH CONSISTENCY
# ============================================================

def check_wavelengths(wavelengths):

    checks = {}

    checks["band_count"] = len(wavelengths)

    checks["minimum_wavelength"] = float(
        np.min(wavelengths)
    )

    checks["maximum_wavelength"] = float(
        np.max(wavelengths)
    )

    checks["expected_band_count"] = (
        len(wavelengths) == EXPECTED_BANDS
    )

    checks["expected_wavelength_range"] = (
        abs(np.min(wavelengths) - EXPECTED_MIN_WAVELENGTH)
        <= WAVELENGTH_TOLERANCE
        and
        abs(np.max(wavelengths) - EXPECTED_MAX_WAVELENGTH)
        <= WAVELENGTH_TOLERANCE
    )

    differences = np.diff(wavelengths)

    checks["strictly_increasing"] = bool(
        np.all(differences > 0)
    )

    checks["duplicate_wavelengths"] = int(
        len(wavelengths) - len(np.unique(wavelengths))
    )

    checks["uniform_spacing"] = (
        bool(
            np.allclose(
                differences,
                1.0,
                atol=WAVELENGTH_TOLERANCE
            )
        )
        if len(differences) > 0
        else False
    )

    return checks


# ============================================================
# REFLECTANCE QUALITY CHECKS
# ============================================================

def check_reflectance(reflectance):

    finite_mask = np.isfinite(reflectance)

    valid_values = reflectance[finite_mask]

    if len(valid_values) == 0:
        raise ValueError("No finite reflectance values found.")

    negative_count = int(
        np.sum(valid_values < 0)
    )

    above_one_count = int(
        np.sum(valid_values > 1)
    )

    above_1_2_count = int(
        np.sum(valid_values > 1.2)
    )

    above_1_5_count = int(
        np.sum(valid_values > 1.5)
    )

    return {
        "minimum_reflectance": float(np.min(valid_values)),
        "maximum_reflectance": float(np.max(valid_values)),
        "mean_reflectance": float(np.mean(valid_values)),
        "median_reflectance": float(np.median(valid_values)),
        "std_reflectance": float(np.std(valid_values)),
        "negative_values": negative_count,
        "values_above_1": above_one_count,
        "values_above_1_2": above_1_2_count,
        "values_above_1_5": above_1_5_count,
        "nan_or_infinite_values": int(
            len(reflectance) - np.sum(finite_mask)
        ),
        "valid_values": int(np.sum(finite_mask)),
    }


# ============================================================
# GENERATE INDIVIDUAL SPECTRAL PLOT
# ============================================================

def create_spectral_plot(
    wavelengths,
    reflectance,
    filename,
    category
):

    valid = (
        np.isfinite(wavelengths)
        & np.isfinite(reflectance)
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        wavelengths[valid],
        reflectance[valid],
        linewidth=0.8
    )

    plt.axhline(
        y=1.0,
        linestyle="--",
        linewidth=1,
        label="Reflectance = 1"
    )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance")

    plt.title(
        f"{filename} | Category: {category}"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_name = (
        Path(filename).stem.replace(".", "_")
        + ".png"
    )

    plt.savefig(
        PLOT_DIR / output_name,
        dpi=150
    )

    plt.close()


# ============================================================
# PROCESS ALL SPECTRA
# ============================================================

def main():

    print("=" * 65)
    print("FIELD SPECTRAL QUALITY AUDIT")
    print("=" * 65)

    spectral_files = find_spectral_files()

    print(
        f"\nTotal Field spectrum files found: "
        f"{len(spectral_files)}"
    )

    if not spectral_files:
        raise FileNotFoundError(
            f"No spectral files found in: {DATA_ROOT}"
        )

    results = []
    errors = []

    for index, (category, file_path) in enumerate(
        spectral_files,
        start=1
    ):

        print(
            f"\n[{index}/{len(spectral_files)}] "
            f"Processing: {file_path.name}"
        )

        try:

            wavelengths, reflectance, invalid_rows, numeric_rows = (
                read_spectrum(file_path)
            )

            wavelength_stats = check_wavelengths(
                wavelengths
            )

            reflectance_stats = check_reflectance(
                reflectance
            )

            # Identify potential quality issues.
            flags = []

            if not wavelength_stats["expected_band_count"]:
                flags.append("Unexpected band count")

            if not wavelength_stats["expected_wavelength_range"]:
                flags.append("Unexpected wavelength range")

            if not wavelength_stats["strictly_increasing"]:
                flags.append("Wavelengths not strictly increasing")

            if not wavelength_stats["uniform_spacing"]:
                flags.append("Non-uniform wavelength spacing")

            if wavelength_stats["duplicate_wavelengths"] > 0:
                flags.append("Duplicate wavelengths")

            if reflectance_stats["negative_values"] > 0:
                flags.append("Negative reflectance")

            if reflectance_stats["values_above_1"] > 0:
                flags.append("Reflectance above 1")

            if reflectance_stats["nan_or_infinite_values"] > 0:
                flags.append("NaN or infinite values")

            if invalid_rows > 0:
                flags.append("Unparsed text rows containing digits")

            if not flags:
                flags.append("No issues detected by basic checks")

            record = {
                "Filename": file_path.name,
                "Category": category,
                "Relative path": str(
                    file_path.relative_to(DATA_ROOT)
                ),
                "Numeric rows": numeric_rows,
                "Unparsed rows containing digits": invalid_rows,
                **wavelength_stats,
                **reflectance_stats,
                "Quality flags": "; ".join(flags),
            }

            results.append(record)

            create_spectral_plot(
                wavelengths,
                reflectance,
                file_path.name,
                category
            )

        except Exception as error:

            print(f"ERROR: {error}")

            errors.append({
                "Filename": file_path.name,
                "Category": category,
                "Error": str(error),
            })

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    df = pd.DataFrame(results)

    summary_path = OUTPUT_ROOT / "field_quality_summary.csv"

    df.to_csv(
        summary_path,
        index=False
    )

    error_df = pd.DataFrame(errors)

    error_path = OUTPUT_ROOT / "field_quality_errors.csv"

    error_df.to_csv(
        error_path,
        index=False
    )

    # ========================================================
    # CATEGORY SUMMARY
    # ========================================================

    if not df.empty:

        category_summary = (
            df.groupby("Category")
            .agg(
                Files=("Filename", "count"),
                Files_above_1=(
                    "values_above_1",
                    lambda x: int((x > 0).sum())
                ),
                Files_with_negative_values=(
                    "negative_values",
                    lambda x: int((x > 0).sum())
                ),
                Total_values_above_1=(
                    "values_above_1",
                    "sum"
                ),
                Average_max_reflectance=(
                    "maximum_reflectance",
                    "mean"
                ),
            )
            .reset_index()
        )

        category_summary.to_csv(
            OUTPUT_ROOT / "field_category_summary.csv",
            index=False
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("FIELD SPECTRAL QUALITY AUDIT COMPLETE")
    print("=" * 65)

    print(f"Files discovered: {len(spectral_files)}")
    print(f"Successfully processed: {len(results)}")
    print(f"Files with reading errors: {len(errors)}")

    if not df.empty:

        print(
            "Files with reflectance above 1:",
            int((df["values_above_1"] > 0).sum())
        )

        print(
            "Files with negative reflectance:",
            int((df["negative_values"] > 0).sum())
        )

        print(
            "Files with unexpected band count:",
            int((~df["expected_band_count"]).sum())
        )

        print(
            "Total measurements above 1:",
            int(df["values_above_1"].sum())
        )

        print(
            "Overall maximum reflectance:",
            round(df["maximum_reflectance"].max(), 6)
        )

    print("\nOUTPUT FILES")
    print("-----------------------------------")
    print(summary_path)
    print(error_path)
    print(OUTPUT_ROOT / "field_category_summary.csv")
    print(PLOT_DIR)

    print("\nDo not clip or normalize unusual values yet.")


if __name__ == "__main__":
    main()
