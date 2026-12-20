
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from run_experiment import read_spectrum


DATA_DIR = Path("data/reference_spectra")

FOLD_FILE = Path("outputs/location_folds/fold_3.csv")

OUTPUT_DIR = Path("outputs/bajoca_investigation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD BAJOCA TEST DATA
# --------------------------------------------------

fold = pd.read_csv(FOLD_FILE)

metadata = fold[
    (fold["partition"] == "test") &
    (fold["location_group"] == "bajoca_open_pit_mine")
].copy()

metadata["class"] = metadata["evaluation_class"].map({
    "TA": "TA",
    "lithium_mineral": "petalite"
})

if metadata["class"].isna().any():
    raise ValueError("Unexpected class label.")

# --------------------------------------------------
# LOAD SPECTRA
# --------------------------------------------------

spectra = []
valid_rows = []
wavelengths = None

for _, row in metadata.iterrows():

    filename = str(row["spectrum_name"]) + ".txt"
    matches = list(DATA_DIR.rglob(filename))

    if len(matches) != 1:
        print("Skipping:", filename)
        continue

    wl, reflectance = read_spectrum(matches[0])

    if wavelengths is None:
        wavelengths = wl
    elif not np.allclose(wavelengths, wl):
        raise ValueError("Wavelength grid mismatch.")

    spectra.append(reflectance)
    valid_rows.append(row)

X = np.asarray(spectra)
metadata = pd.DataFrame(valid_rows).reset_index(drop=True)

print("Loaded spectra:", len(X))


# --------------------------------------------------
# COHEN'S D EFFECT SIZE
# --------------------------------------------------

def cohens_d(a, b):

    n1 = len(a)
    n2 = len(b)

    mean1 = np.mean(a, axis=0)
    mean2 = np.mean(b, axis=0)

    var1 = np.var(a, axis=0, ddof=1)
    var2 = np.var(b, axis=0, ddof=1)

    pooled_variance = (
        ((n1 - 1) * var1) +
        ((n2 - 1) * var2)
    ) / (n1 + n2 - 2)

    pooled_std = np.sqrt(pooled_variance)

    pooled_std[pooled_std < 1e-12] = np.nan

    return (mean2 - mean1) / pooled_std


# --------------------------------------------------
# ANALYSE EACH INSTRUMENT
# --------------------------------------------------

all_results = []
region_results = []

instruments = metadata[
    "acquisition_equipment"
].unique()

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

    TA = X[ta_indices]
    PET = X[pet_indices]

    print("\nInstrument:", instrument)
    print("TA samples:", len(TA))
    print("Petalite samples:", len(PET))

    if len(TA) < 2 or len(PET) < 2:
        print("Insufficient samples.")
        continue

    d = cohens_d(TA, PET)

    result = pd.DataFrame({
        "instrument": instrument,
        "wavelength_nm": wavelengths,
        "cohens_d": d,
        "absolute_cohens_d": np.abs(d)
    })

    result = result.dropna()

    all_results.append(result)

    # Top 20 separating wavelengths
    top = result.nlargest(
        20,
        "absolute_cohens_d"
    )

    print("\nTop 20 separating wavelengths:")
    print(
        top[
            ["wavelength_nm", "cohens_d",
             "absolute_cohens_d"]
        ].to_string(index=False)
    )

    top.to_csv(
        OUTPUT_DIR /
        f"top_wavelengths_{instrument.replace(' ', '_')}.csv",
        index=False
    )

    # --------------------------------------------------
    # REGION-LEVEL ANALYSIS
    # --------------------------------------------------

    regions = {
        "Visible_350_700": (350, 700),
        "NIR_700_1300": (700, 1300),
        "SWIR_1300_1800": (1300, 1800),
        "Water_absorption_1800_2000": (1800, 2000),
        "SWIR_2000_2500": (2000, 2500)
    }

    for region_name, (low, high) in regions.items():

        region = result[
            (result["wavelength_nm"] >= low) &
            (result["wavelength_nm"] <= high)
        ]

        region_results.append({
            "instrument": instrument,
            "region": region_name,
            "mean_absolute_cohens_d":
                region["absolute_cohens_d"].mean(),
            "maximum_absolute_cohens_d":
                region["absolute_cohens_d"].max()
        })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

combined = pd.concat(
    all_results,
    ignore_index=True
)

combined.to_csv(
    OUTPUT_DIR / "bajoca_wavelength_separation.csv",
    index=False
)

regions = pd.DataFrame(region_results)

regions.to_csv(
    OUTPUT_DIR / "bajoca_region_separation.csv",
    index=False
)

print("\nREGION-LEVEL SEPARATION")
print(regions.to_string(index=False))


# --------------------------------------------------
# PLOT EFFECT SIZE
# --------------------------------------------------

plt.figure(figsize=(15, 6))

for instrument in combined["instrument"].unique():

    subset = combined[
        combined["instrument"] == instrument
    ]

    plt.plot(
        subset["wavelength_nm"],
        subset["absolute_cohens_d"],
        label=instrument,
        alpha=0.8
    )

plt.axhline(
    0.8,
    linestyle="--",
    label="0.8 effect-size reference"
)

plt.xlabel("Wavelength (nm)")
plt.ylabel("Absolute Cohen's d")
plt.title(
    "Bajoca: TA vs Petalite Wavelength Separation"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "bajoca_wavelength_effect_size.png",
    dpi=200
)

plt.close()

print("\nAnalysis completed.")
print("Results saved in:", OUTPUT_DIR)
