
import numpy as np
from run_experiment import load_dataset

X, y, names, wavelengths = load_dataset(
    "data/reference_spectra"
)

# Investigate the most important wavelength regions
regions = [445, 1278, 2500]
window = 5

print("\n--- CLASS-WISE SPECTRAL COMPARISON ---")

for center in regions:
    mask = (
        (wavelengths >= center - window) &
        (wavelengths <= center + window)
    )

    region_values = X[:, mask].mean(axis=1)

    print(f"\nRegion: {center-window}-{center+window} nm")

    for class_name in np.unique(y):
        values = region_values[y == class_name]

        print(
            f"{class_name:28s} "
            f"Count: {len(values):3d} "
            f"Mean: {values.mean():.5f} "
            f"Std: {values.std():.5f}"
        )
