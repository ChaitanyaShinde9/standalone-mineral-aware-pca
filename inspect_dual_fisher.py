
import numpy as np
import pandas as pd

from run_experiment import load_dataset

X, y, names, wavelengths = load_dataset(
    "data/reference_spectra"
)

lithium_classes = [
    "spodumene",
    "lepidolite",
    "petalite"
]

# Objective 1: Lithium vs non-lithium
y_binary = np.where(
    np.isin(y, lithium_classes),
    "lithium",
    "non_lithium"
)

# Objective 2: Separate the three lithium minerals
lithium_mask = np.isin(y, lithium_classes)

X_lithium = X[lithium_mask]
y_lithium = y[lithium_mask]


def fisher_score(X, labels):
    grand_mean = X.mean(axis=0)

    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])

    for c in np.unique(labels):
        xc = X[labels == c]
        class_mean = xc.mean(axis=0)

        between += len(xc) * (
            class_mean - grand_mean
        ) ** 2

        within += (
            (xc - class_mean) ** 2
        ).sum(axis=0)

    return (
        between / len(X)
    ) / (
        within / len(X) + 1e-10
    )


binary_fisher = fisher_score(X, y_binary)

mineral_fisher = fisher_score(
    X_lithium,
    y_lithium
)

results = pd.DataFrame({
    "wavelength_nm": wavelengths,
    "lithium_vs_non_lithium": binary_fisher,
    "mineral_type_separation": mineral_fisher
})

results.to_csv(
    "outputs/dual_fisher_importance.csv",
    index=False
)

print("\nTOP 15: LITHIUM VS NON-LITHIUM")

print(
    results.nlargest(
        15, "lithium_vs_non_lithium"
    ).to_string(index=False)
)

print("\nTOP 15: LITHIUM MINERAL SEPARATION")

print(
    results.nlargest(
        15, "mineral_type_separation"
    ).to_string(index=False)
)
