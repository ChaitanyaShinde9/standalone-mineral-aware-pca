
from pathlib import Path
import re
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from run_experiment import (
    read_spectrum,
    label_from_filename,
    MineralAwarePCA
)


# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/reference_spectra")
FOLD_DIR = Path("outputs/location_folds")

OUTPUT_DIR = Path("outputs/wavelength_region_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_COMPONENTS = 10

REGIONS = {
    "full_spectrum": (350, 2500),
    "visible_nir": (350, 1300),
    "swir_1": (1300, 1800),
    "swir_2": (1800, 2500)
}

METHODS = [
    "ordinary_pca",
    "mineral_aware_pca"
]


# ==================================================
# 1. INDEX ACTUAL SPECTRUM FILES
# ==================================================

print("\nIndexing spectrum files...")

actual_files = {}

for path in DATA_DIR.rglob("*.txt"):
    key = path.stem

    if key in actual_files:
        raise ValueError(
            f"Duplicate spectrum filename: {key}"
        )

    actual_files[key] = path

print("Actual spectrum files:", len(actual_files))


# ==================================================
# 2. LOAD AND CACHE SPECTRA
# ==================================================

spectrum_cache = {}
wavelengths = None


def get_spectrum(spectrum_name):

    global wavelengths

    name = Path(str(spectrum_name)).name

    if name.endswith(".txt"):
        name = name[:-4]

    if name not in actual_files:
        raise FileNotFoundError(
            f"Spectrum not found: {name}"
        )

    if name not in spectrum_cache:

        wl, reflectance = read_spectrum(
            actual_files[name]
        )

        if wavelengths is None:
            wavelengths = wl

        elif not np.allclose(wavelengths, wl):
            raise ValueError(
                f"Wavelength mismatch: {name}"
            )

        spectrum_cache[name] = reflectance

    return spectrum_cache[name]


# ==================================================
# 3. LOAD FOLD FILES
# ==================================================

fold_files = sorted(
    [
        p for p in FOLD_DIR.glob("fold_*.csv")
        if re.fullmatch(r"fold_\d+", p.stem)
    ],
    key=lambda p: int(p.stem.split("_")[1])
)

if len(fold_files) != 9:
    raise ValueError(
        f"Expected 9 fold files, found {len(fold_files)}"
    )

print("\nNumber of folds:", len(fold_files))


# ==================================================
# 4. METRIC FUNCTION
# ==================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_lithium": precision_score(
            y_true,
            y_pred,
            pos_label="lithium",
            zero_division=0
        ),

        "recall_lithium": recall_score(
            y_true,
            y_pred,
            pos_label="lithium",
            zero_division=0
        ),

        "f1_lithium": f1_score(
            y_true,
            y_pred,
            pos_label="lithium",
            zero_division=0
        )
    }


# ==================================================
# 5. PROCESS ALL REGIONS AND FOLDS
# ==================================================

fold_metrics = []
all_predictions = []

for fold_path in fold_files:

    fold_number = int(fold_path.stem.split("_")[1])

    print("\n" + "=" * 65)
    print("PROCESSING FOLD", fold_number)
    print("=" * 65)

    fold_df = pd.read_csv(fold_path)

    train_df = fold_df[
        fold_df["partition"] == "train"
    ].copy()

    test_df = fold_df[
        fold_df["partition"] == "test"
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Empty partition in fold {fold_number}"
        )

    train_locations = set(
        train_df["location_group"].astype(str)
    )

    test_locations = set(
        test_df["location_group"].astype(str)
    )

    if train_locations.intersection(test_locations):
        raise ValueError(
            f"Location leakage in fold {fold_number}"
        )

    # ----------------------------------------------
    # Load training and testing spectra
    # ----------------------------------------------

    X_train_full = np.vstack([
        get_spectrum(name)
        for name in train_df["spectrum_name"]
    ])

    X_test_full = np.vstack([
        get_spectrum(name)
        for name in test_df["spectrum_name"]
    ])

    # Original mineral labels are needed by
    # MineralAwarePCA for its Fisher calculations.

    y_train_original = np.array([
        label_from_filename(
            actual_files[
                Path(str(name)).stem
                if str(name).endswith(".txt")
                else Path(str(name)).name
            ]
        )
        for name in train_df["spectrum_name"]
    ])

    # Convert to binary detection labels.

    lithium_classes = {
        "spodumene",
        "lepidolite",
        "petalite"
    }

    def binary_label(label):
        if label in lithium_classes:
            return "lithium"

        if label == "training_area_background":
            return "non_lithium"

        raise ValueError(
            f"Unexpected class in Part A: {label}"
        )

    y_train = np.array([
        binary_label(label)
        for label in y_train_original
    ])

    y_test_original = np.array([
        label_from_filename(
            actual_files[
                Path(str(name)).stem
                if str(name).endswith(".txt")
                else Path(str(name)).name
            ]
        )
        for name in test_df["spectrum_name"]
    ])

    y_test = np.array([
        binary_label(label)
        for label in y_test_original
    ])

    print("Training samples:", len(X_train_full))
    print("Testing samples :", len(X_test_full))

    # ----------------------------------------------
    # Test each wavelength region
    # ----------------------------------------------

    for region_name, (low, high) in REGIONS.items():

        band_mask = (
            (wavelengths >= low) &
            (wavelengths <= high)
        )

        X_train = X_train_full[:, band_mask]
        X_test = X_test_full[:, band_mask]

        if X_train.shape[1] < N_COMPONENTS:
            raise ValueError(
                f"Not enough bands in {region_name}"
            )

        n_components = min(
            N_COMPONENTS,
            len(X_train) - 1,
            X_train.shape[1]
        )

        print(
            f"\nRegion: {region_name} "
            f"({low}-{high} nm, "
            f"{X_train.shape[1]} bands)"
        )

        # ------------------------------------------
        # Ordinary PCA
        # ------------------------------------------

        ordinary_pca = PCA(
            n_components=n_components
        )

        Z_train_ordinary = ordinary_pca.fit_transform(
            X_train
        )

        Z_test_ordinary = ordinary_pca.transform(
            X_test
        )

        # ------------------------------------------
        # Mineral-Aware PCA
        # ------------------------------------------

        aware_pca = MineralAwarePCA(
            n_components=n_components
        )

        aware_pca.fit(
            X_train,
            y_train_original
        )

        Z_train_aware = aware_pca.transform(
            X_train
        )

        Z_test_aware = aware_pca.transform(
            X_test
        )

        # ------------------------------------------
        # Train and evaluate both classifiers
        # ------------------------------------------

        feature_sets = {
            "ordinary_pca": (
                Z_train_ordinary,
                Z_test_ordinary
            ),

            "mineral_aware_pca": (
                Z_train_aware,
                Z_test_aware
            )
        }

        for method, (Z_train, Z_test) in feature_sets.items():

            model = RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )

            model.fit(Z_train, y_train)

            predictions = model.predict(Z_test)

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            fold_metrics.append({
                "fold": fold_number,
                "location": test_df[
                    "location_group"
                ].iloc[0],
                "region": region_name,
                "method": method,
                "bands": X_train.shape[1],
                "components": n_components,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                **metrics
            })

            for i, (_, row) in enumerate(
                test_df.iterrows()
            ):

                all_predictions.append({
                    "fold": fold_number,
                    "location": row["location_group"],
                    "spectrum_name": row["spectrum_name"],
                    "actual": y_test[i],
                    "predicted": predictions[i],
                    "region": region_name,
                    "method": method
                })

            print(
                f"{method}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Precision={metrics['precision_lithium']:.4f}, "
                f"Recall={metrics['recall_lithium']:.4f}, "
                f"F1={metrics['f1_lithium']:.4f}"
            )


# ==================================================
# 6. SAVE FOLD RESULTS
# ==================================================

fold_metrics_df = pd.DataFrame(fold_metrics)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "region_fold_metrics.csv",
    index=False
)

predictions_df = pd.DataFrame(all_predictions)

predictions_df.to_csv(
    OUTPUT_DIR / "region_cv_predictions.csv",
    index=False
)


# ==================================================
# 7. POOLED OUT-OF-FOLD COMPARISON
# ==================================================

comparison_rows = []

for region_name in REGIONS:

    for method in METHODS:

        subset = predictions_df[
            (predictions_df["region"] == region_name) &
            (predictions_df["method"] == method)
        ]

        y_true = subset["actual"].to_numpy()
        y_pred = subset["predicted"].to_numpy()

        metrics = calculate_metrics(
            y_true,
            y_pred
        )

        comparison_rows.append({
            "region": region_name,
            "method": method,
            "samples": len(subset),
            **metrics
        })

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=["non_lithium", "lithium"]
        )

        cm_df = pd.DataFrame(
            cm,
            index=[
                "actual_non_lithium",
                "actual_lithium"
            ],
            columns=[
                "predicted_non_lithium",
                "predicted_lithium"
            ]
        )

        cm_df.to_csv(
            OUTPUT_DIR /
            f"confusion_{region_name}_{method}.csv"
        )


comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    OUTPUT_DIR / "region_model_comparison.csv",
    index=False
)


# ==================================================
# 8. PRINT FINAL COMPARISON
# ==================================================

print("\n" + "=" * 65)
print("FINAL WAVELENGTH REGION COMPARISON")
print("=" * 65)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nAll results saved in:")
print(OUTPUT_DIR)
