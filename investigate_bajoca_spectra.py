
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from run_experiment import read_spectrum


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data/reference_spectra")

FOLD_FILE = Path("outputs/location_folds/fold_3.csv")

PREDICTION_FILE = Path(
    "outputs/location_evaluation/location_cv_predictions.csv"
)

OUTPUT_DIR = Path("outputs/bajoca_investigation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. LOAD BAJOCA TEST SAMPLES
# --------------------------------------------------

print("\nLoading Bajoca test samples...")

fold = pd.read_csv(FOLD_FILE)

bajoca = fold[
    (fold["partition"] == "test") &
    (fold["location_group"] == "bajoca_open_pit_mine")
].copy()

predictions = pd.read_csv(PREDICTION_FILE)

predictions = predictions[
    predictions["fold"] == 3
].copy()

# Convert the two prediction methods into columns.
prediction_table = predictions.pivot(
    index="spectrum_name",
    columns="method",
    values="predicted"
).reset_index()

bajoca = bajoca.merge(
    prediction_table,
    on="spectrum_name",
    how="left"
)

print("Bajoca samples:", len(bajoca))


# --------------------------------------------------
# 2. LOAD ACTUAL SPECTRAL FILES
# --------------------------------------------------

print("\nLoading reflectance spectra...")

spectra = []
wavelengths = None
valid_rows = []

for _, row in bajoca.iterrows():

    filename = str(row["spectrum_name"]) + ".txt"

    matches = list(DATA_DIR.rglob(filename))

    if len(matches) != 1:
        print("File not uniquely found:", filename)
        continue

    wl, reflectance = read_spectrum(matches[0])

    if wavelengths is None:
        wavelengths = wl
    elif not np.allclose(wavelengths, wl):
        raise ValueError(
            f"Wavelength grid mismatch: {filename}"
        )

    spectra.append(reflectance)
    valid_rows.append(row)

X = np.asarray(spectra)

metadata = pd.DataFrame(valid_rows).reset_index(drop=True)

print("Loaded spectra:", len(X))
print("Spectral bands:", X.shape[1])


# --------------------------------------------------
# 3. CLASS LABELS
# --------------------------------------------------

# Convert dataset evaluation labels into two groups.

metadata["class"] = metadata["evaluation_class"].map({
    "TA": "TA",
    "lithium_mineral": "petalite"
})

if metadata["class"].isna().any():
    raise ValueError("Unexpected evaluation class found.")

print("\nClass distribution:")
print(metadata["class"].value_counts())

print("\nInstrument distribution:")
print(pd.crosstab(
    metadata["acquisition_equipment"],
    metadata["class"]
))


# --------------------------------------------------
# 4. CALCULATE CLASS SPECTRAL STATISTICS
# --------------------------------------------------

summary_rows = []
mean_spectra = {}

for instrument in metadata["acquisition_equipment"].unique():

    instrument_mask = (
        metadata["acquisition_equipment"] == instrument
    )

    for class_name in ["TA", "petalite"]:

        class_mask = (
            instrument_mask &
            (metadata["class"] == class_name)
        )

        indices = np.where(class_mask)[0]

        if len(indices) == 0:
            continue

        class_X = X[indices]

        mean_curve = np.mean(class_X, axis=0)
        std_curve = np.std(class_X, axis=0)

        mean_spectra[(instrument, class_name)] = mean_curve

        summary_rows.append({
            "instrument": instrument,
            "class": class_name,
            "sample_count": len(indices),
            "mean_reflectance": np.mean(class_X),
            "mean_spectral_std": np.mean(std_curve),
            "min_reflectance": np.min(class_X),
            "max_reflectance": np.max(class_X)
        })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_DIR / "class_spectral_summary.csv",
    index=False
)

print("\nClass spectral summary:")
print(summary.to_string(index=False))


# --------------------------------------------------
# 5. PLOT MEAN SPECTRAL SIGNATURES
# --------------------------------------------------

instruments = list(
    metadata["acquisition_equipment"].unique()
)

fig, axes = plt.subplots(
    len(instruments),
    1,
    figsize=(13, 5 * len(instruments)),
    squeeze=False
)

for i, instrument in enumerate(instruments):

    ax = axes[i, 0]

    for class_name in ["TA", "petalite"]:

        key = (instrument, class_name)

        if key not in mean_spectra:
            continue

        mean_curve = mean_spectra[key]

        ax.plot(
            wavelengths,
            mean_curve,
            label=class_name
        )

    ax.set_title(
        f"Bajoca Mean Spectral Signatures - {instrument}"
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "bajoca_mean_spectral_curves.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 6. CALCULATE SPECTRAL ANGLE MAPPER DISTANCES
# --------------------------------------------------

def spectral_angle(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return np.nan

    cosine = np.dot(a, b) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


sam_rows = []

for instrument in instruments:

    instrument_mask = (
        metadata["acquisition_equipment"] == instrument
    )

    ta_indices = np.where(
        instrument_mask &
        (metadata["class"] == "TA")
    )[0]

    pet_indices = np.where(
        instrument_mask &
        (metadata["class"] == "petalite")
    )[0]

    if len(ta_indices) == 0 or len(pet_indices) == 0:
        continue

    angles = []

    for i in ta_indices:
        for j in pet_indices:

            angle = spectral_angle(X[i], X[j])

            if np.isfinite(angle):
                angles.append(angle)

    angles = np.asarray(angles)

    sam_rows.append({
        "instrument": instrument,
        "number_of_pairs": len(angles),
        "mean_SAM_degrees": np.mean(angles),
        "median_SAM_degrees": np.median(angles),
        "minimum_SAM_degrees": np.min(angles),
        "maximum_SAM_degrees": np.max(angles),
        "std_SAM_degrees": np.std(angles)
    })

sam_summary = pd.DataFrame(sam_rows)

sam_summary.to_csv(
    OUTPUT_DIR / "bajoca_sam_summary.csv",
    index=False
)

print("\nSAM comparison:")
print(sam_summary.to_string(index=False))


# --------------------------------------------------
# 7. PLOT SAM DISTRIBUTION
# --------------------------------------------------

sam_plot_data = []

for instrument in instruments:

    instrument_mask = (
        metadata["acquisition_equipment"] == instrument
    )

    ta_indices = np.where(
        instrument_mask &
        (metadata["class"] == "TA")
    )[0]

    pet_indices = np.where(
        instrument_mask &
        (metadata["class"] == "petalite")
    )[0]

    if len(ta_indices) == 0 or len(pet_indices) == 0:
        continue

    angles = [
        spectral_angle(X[i], X[j])
        for i in ta_indices
        for j in pet_indices
    ]

    sam_plot_data.append((instrument, angles))

plt.figure(figsize=(10, 6))

plt.boxplot(
    [values for _, values in sam_plot_data],
    tick_labels=[
        name for name, _ in sam_plot_data
    ]
)

plt.ylabel("Spectral Angle (degrees)")
plt.title("Bajoca: TA vs Petalite Spectral Angle")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "bajoca_sam_distribution.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 8. PREDICTION ERROR SUMMARY
# --------------------------------------------------

error_rows = []

for instrument in instruments:

    subset = metadata[
        metadata["acquisition_equipment"] == instrument
    ]

    for class_name in ["TA", "petalite"]:

        class_subset = subset[
            subset["class"] == class_name
        ]

        for method in [
            "ordinary_pca",
            "mineral_aware_pca"
        ]:

            if method not in class_subset.columns:
                continue

            predicted = class_subset[method]

            actual = class_subset["class"].map({
                "TA": "non_lithium",
                "petalite": "lithium"
            })

            false_positive = (
                (actual == "non_lithium") &
                (predicted == "lithium")
            ).sum()

            false_negative = (
                (actual == "lithium") &
                (predicted == "non_lithium")
            ).sum()

            error_rows.append({
                "instrument": instrument,
                "class": class_name,
                "method": method,
                "samples": len(class_subset),
                "false_positives": false_positive,
                "false_negatives": false_negative
            })

error_summary = pd.DataFrame(error_rows)

error_summary.to_csv(
    OUTPUT_DIR / "bajoca_prediction_error_summary.csv",
    index=False
)

print("\nPrediction error summary:")
print(error_summary.to_string(index=False))


# --------------------------------------------------
# COMPLETE
# --------------------------------------------------

print("\nInvestigation completed.")

print("Results saved in:")
print(OUTPUT_DIR)
