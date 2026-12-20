
import numpy as np
from run_experiment import load_dataset

X, y, names, wavelengths = load_dataset(
    "data/reference_spectra"
)

regions = {
    "Lithium detection (414 nm)": (409, 419),
    "Lithium mineral separation (808 nm)": (803, 829)
}

print("\n--- TARGET WAVELENGTH REGION ANALYSIS ---")

for region_name, (low, high) in regions.items():

    mask = (
        (wavelengths >= low) &
        (wavelengths <= high)
    )

    region_values = X[:, mask].mean(axis=1)

    print(f"\n{region_name}: {low}-{high} nm")

    for class_name in np.unique(y):

        values = region_values[y == class_name]

        print(
            f"{class_name:28s} "
            f"Count: {len(values):3d} "
            f"Mean: {values.mean():.5f} "
            f"Std: {values.std():.5f}"
        )
