
from pathlib import Path
import re
import csv
import numpy as np


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Lab spectra"
    / "Raw spectra"
    / "TA"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "normalized_lab_spectra"
    / "TA"
)

AUDIT_DIR = PROJECT_ROOT / "outputs" / "normalized_lab_reflectance"
AUDIT_CSV = AUDIT_DIR / "normalization_audit.csv"


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

EXPECTED_BANDS = 2151
EXPECTED_MIN_WAVELENGTH = 350.0
EXPECTED_MAX_WAVELENGTH = 2500.0

# Small tolerance for floating-point wavelength comparisons
WAVELENGTH_TOLERANCE = 0.01

NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def extract_numeric_values(line):
    """Extract numeric values from one text line."""
    return [
        float(value)
        for value in NUMBER_PATTERN.findall(line)
    ]



def find_data_header(lines):
    """
    Detect SR-6500 percentage-reflectance headers
    and ASD wavelength headers.
    """

    # First identify SR-6500 using its explicit percentage column.
    for index, line in enumerate(lines):
        lower = line.lower()

        if "reflect. %" in lower or "reflect %" in lower:
            return index, "SR-6500"

    # ASD headers may contain digits in the sample filename.
    # Therefore, do not reject a wavelength header just because
    # its text contains numeric characters.
    for index, line in enumerate(lines):
        if "wavelength" in line.lower() or re.search(
            r"\bwvl\b", line, re.IGNORECASE
        ):
            return index, "ASD"

    return None, None


def parse_spectrum(lines, header_index):
    """Read wavelength and reflectance pairs after the column header."""

    wavelengths = []
    reflectance = []

    for line in lines[header_index + 1:]:
        values = extract_numeric_values(line)

        if len(values) < 2:
            continue

        wavelength = values[0]
        value = values[1]

        # Ignore unrelated numeric metadata if encountered.
        if not (200 <= wavelength <= 3000):
            continue

        wavelengths.append(wavelength)
        reflectance.append(value)

    return np.asarray(wavelengths), np.asarray(reflectance)


def check_wavelengths(wavelengths):
    """Validate wavelength count, range, ordering and spacing."""

    problems = []

    if len(wavelengths) != EXPECTED_BANDS:
        problems.append(
            f"Expected {EXPECTED_BANDS} bands, found {len(wavelengths)}"
        )

    if len(wavelengths) == 0:
        problems.append("No wavelength data found")
        return problems

    if not np.all(np.isfinite(wavelengths)):
        problems.append("Non-finite wavelength values")

    if np.any(np.diff(wavelengths) <= 0):
        problems.append("Wavelengths are not strictly increasing")

    if abs(wavelengths[0] - EXPECTED_MIN_WAVELENGTH) > WAVELENGTH_TOLERANCE:
        problems.append(
            f"Unexpected first wavelength: {wavelengths[0]:.2f}"
        )

    if abs(wavelengths[-1] - EXPECTED_MAX_WAVELENGTH) > WAVELENGTH_TOLERANCE:
        problems.append(
            f"Unexpected last wavelength: {wavelengths[-1]:.2f}"
        )

    return problems


# ---------------------------------------------------------
# PROCESS ONE FILE
# ---------------------------------------------------------

def process_file(file_path):
    result = {
        "filename": file_path.name,
        "instrument": "Unknown",
        "status": "FAILED",
        "bands": 0,
        "original_min": None,
        "original_max": None,
        "normalized_min": None,
        "normalized_max": None,
        "conversion": "None",
        "output_file": "",
        "issues": ""
    }

    try:
        lines = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines(keepends=True)

        header_index, instrument = find_data_header(lines)

        if header_index is None:
            raise ValueError(
                "Could not identify a supported wavelength/reflectance header"
            )

        result["instrument"] = instrument

        # SR-6500 conversion is permitted only when the explicit
        # percentage-reflectance column header is present.
        if instrument == "SR-6500":
            header_text = lines[header_index].lower()

            if "reflect. %" not in header_text and "reflect %" not in header_text:
                raise ValueError(
                    "SR-6500 percentage-reflectance header not verified"
                )

            conversion_factor = 0.01
            result["conversion"] = "Divided by 100"

        else:
            conversion_factor = 1.0
            result["conversion"] = "No conversion (ASD fraction)"

        wavelengths, original_values = parse_spectrum(
            lines,
            header_index
        )

        result["bands"] = len(wavelengths)

        if len(original_values) == 0:
            raise ValueError("No spectral measurements found")

        if not np.all(np.isfinite(original_values)):
            raise ValueError("Non-finite reflectance values found")

        result["original_min"] = float(np.min(original_values))
        result["original_max"] = float(np.max(original_values))

        wavelength_problems = check_wavelengths(wavelengths)

        normalized_values = original_values * conversion_factor

        result["normalized_min"] = float(np.min(normalized_values))
        result["normalized_max"] = float(np.max(normalized_values))

        if np.any(normalized_values < 0) or np.any(normalized_values > 1):
            raise ValueError(
                "Normalized reflectance outside [0, 1]; file not saved"
            )

        if wavelength_problems:
            raise ValueError("; ".join(wavelength_problems))

        # Preserve the original directory's files.
        # Processed files are written only to OUTPUT_DIR.
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / file_path.name

        output_lines = lines[:header_index + 1]

        # Clarify the output units in the data-column heading.
        if instrument == "SR-6500":
            output_lines[-1] = re.sub(
                r"Reflect\.?\s*%",
                "Reflectance (fraction)",
                output_lines[-1],
                flags=re.IGNORECASE
            )

        # Add a processing note to the output file.
        output_lines.append(
            "# Normalization: "
            + result["conversion"]
            + "\n"
        )

        for wavelength, value in zip(wavelengths, normalized_values):
            output_lines.append(
                f"{wavelength:.1f}\t{value:.8f}\n"
            )

        output_path.write_text(
            "".join(output_lines),
            encoding="utf-8"
        )

        result["status"] = "SUCCESS"
        result["output_file"] = str(output_path)

    except Exception as error:
        result["status"] = "SKIPPED"
        result["issues"] = str(error)

    return result


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("\nLAB REFLECTANCE NORMALIZATION")
    print("=" * 65)

    print(f"Input folder : {INPUT_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")

    if not INPUT_DIR.exists():
        print("\nERROR: Input folder does not exist.")
        print("Check the DATA_ROOT path in this script.")
        return

    files = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    )

    print(f"\nSpectral files found: {len(files)}")

    if not files:
        print("No .txt files found.")
        return

    results = []

    for index, file_path in enumerate(files, start=1):
        result = process_file(file_path)
        results.append(result)

        print(
            f"[{index:03d}/{len(files):03d}] "
            f"{file_path.name}: {result['status']}"
        )

        if result["issues"]:
            print(f"    WARNING: {result['issues']}")

    # -----------------------------------------------------
    # SAVE AUDIT CSV
    # -----------------------------------------------------

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "filename",
        "instrument",
        "status",
        "bands",
        "original_min",
        "original_max",
        "normalized_min",
        "normalized_max",
        "conversion",
        "output_file",
        "issues"
    ]

    with AUDIT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # -----------------------------------------------------
    # TERMINAL SUMMARY
    # -----------------------------------------------------

    successful = [
        row for row in results
        if row["status"] == "SUCCESS"
    ]

    skipped = [
        row for row in results
        if row["status"] != "SUCCESS"
    ]

    sr_files = [
        row for row in successful
        if row["instrument"] == "SR-6500"
    ]

    asd_files = [
        row for row in successful
        if row["instrument"] == "ASD"
    ]

    print("\n" + "=" * 65)
    print("NORMALIZATION SUMMARY")
    print("=" * 65)

    print(f"Total files found       : {len(files)}")
    print(f"Successfully normalized: {len(successful)}")
    print(f"Skipped / failed       : {len(skipped)}")

    print("\nINSTRUMENT SUMMARY")
    print("-" * 65)

    print(f"SR-6500 files processed: {len(sr_files)}")
    print(f"ASD files processed    : {len(asd_files)}")

    print("\nCONVERSION APPLIED")
    print("-" * 65)

    print("SR-6500: Reflectance (%) / 100")
    print("ASD    : Kept unchanged (already fractional)")

    if successful:
        all_min = min(row["normalized_min"] for row in successful)
        all_max = max(row["normalized_max"] for row in successful)

        print("\nNORMALIZED REFLECTANCE RANGE")
        print("-" * 65)
        print(f"Minimum reflectance: {all_min:.8f}")
        print(f"Maximum reflectance: {all_max:.8f}")
        print("All successfully saved values are within [0, 1].")

    if skipped:
        print("\nFILES REQUIRING ATTENTION")
        print("-" * 65)

        for row in skipped:
            print(f"{row['filename']}: {row['issues']}")

    print("\nOUTPUTS")
    print("-" * 65)
    print(f"Normalized spectra: {OUTPUT_DIR}")
    print(f"Audit report       : {AUDIT_CSV}")

    print("\nOriginal spectral files were not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
