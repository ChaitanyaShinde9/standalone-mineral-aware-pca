
from pathlib import Path
import numpy as np

DATA_DIR = Path("data/reference_spectra")

def inspect_spectrum(path):
    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    values = []
    wavelengths = []

    for line in lines:
        parts = line.strip().replace(",", " ").split()

        if len(parts) < 2:
            continue

        try:
            wavelength = float(parts[0])
            reflectance = float(parts[1])

            # Accept only the expected spectral range
            if 350 <= wavelength <= 2500:
                wavelengths.append(wavelength)
                values.append(reflectance)

        except ValueError:
            continue

    if not values:
        return None

    values = np.asarray(values, dtype=float)
    wavelengths = np.asarray(wavelengths, dtype=float)

    # SR-6500 files contain percentage reflectance.
    # ASD files contain decimal reflectance.
    is_sr6500 = path.name.lower().endswith(".sr.txt")

    if is_sr6500:
        values = values / 100.0

    valid = np.isfinite(values)

    return wavelengths[valid], values[valid]


all_values = []
valid_files = 0
invalid_files = []

for path in DATA_DIR.rglob("*.txt"):
    result = inspect_spectrum(path)

    if result is None:
        invalid_files.append(path.name)
        continue

    wavelengths, reflectance = result

    if len(reflectance) != 2151:
        print(
            "Unexpected band count:",
            path.name,
            len(reflectance)
        )

    valid_files += 1
    all_values.extend(reflectance)

all_values = np.asarray(all_values)

print("\n--- CORRECTED SPECTRAL VALIDATION ---")
print("Valid files:", valid_files)
print("Invalid files:", len(invalid_files))

if len(all_values):
    print("Total reflectance values:", len(all_values))
    print("Minimum:", np.min(all_values))
    print("Maximum:", np.max(all_values))
    print("Mean:", np.mean(all_values))
    print("Median:", np.median(all_values))
    print(
        "Values outside 0-1:",
        np.sum((all_values < 0) | (all_values > 1))
    )

if invalid_files:
    print("\nInvalid files:")
    for name in invalid_files:
        print(name)
