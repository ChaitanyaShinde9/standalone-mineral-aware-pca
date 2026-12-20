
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
    confusion_matrix,
    classification_report
)

# Reuse your existing implementation
from run_experiment import (
    read_spectrum,
    label_from_filename,
    MineralAwarePCA
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_DIR = Path("data/reference_spectra")
FOLD_DIR = Path("outputs/location_folds")
OUTPUT_DIR = Path("outputs/location_evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_COMPONENTS = 10
RANDOM_STATE = 42

CLASS_NAMES = ["non_lithium", "lithium"]


# ==================================================
# 2. NORMALIZE FILENAMES
# ==================================================

def normalize_filename(name):

    name = str(name).strip().lower()

    if name.endswith(".txt"):
        name = name[:-4]

    return name


# ==================================================
# 3. INDEX ACTUAL SPECTRUM FILES
# ==================================================

print("\nLoading spectrum file index...")

actual_files = {}

for path in DATA_DIR.rglob("*.txt"):

    if path.name.lower() == "readme.txt":
        continue

    key = normalize_filename(path.name)

    if key in actual_files:
        raise ValueError(
            f"Duplicate actual spectrum filename: {key}"
        )

    actual_files[key] = path

print("Actual spectrum files:", len(actual_files))


# ==================================================
# 4. LOAD AND CACHE SPECTRA
# ==================================================

spectrum_cache = {}
wavelength_grid = None

def get_spectrum(spectrum_name):

    global wavelength_grid

    key = normalize_filename(spectrum_name)

    if key not in actual_files:
        raise FileNotFoundError(
            f"Spectrum not found: {spectrum_name}"
        )

    if key not in spectrum_cache:

        path = actual_files[key]

        wl, reflectance = read_spectrum(path)

        if wavelength_grid is None:
            wavelength_grid = wl
        elif not np.array_equal(wavelength_grid, wl):
            raise ValueError(
                f"Wavelength grid mismatch: {path.name}"
            )

        spectrum_cache[key] = reflectance

    return spectrum_cache[key]


# ==================================================
# 5. CONVERT ORIGINAL LABELS TO BINARY LABELS
# ==================================================

def binary_label(original_label):

    lithium_classes = {
        "spodumene",
        "lepidolite",
        "petalite"
    }

    if original_label in lithium_classes:
        return "lithium"

    if original_label in {
        "training_area_background",
        "spectral_confuser"
    }:
        return "non_lithium"

    raise ValueError(
        f"Unknown class: {original_label}"
    )


# ==================================================
# 6. CLASSIFIER
# ==================================================

def create_classifier():

    return RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )


# ==================================================
# 7. METRIC CALCULATION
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
# 8. DISCOVER FOLD FILES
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
        f"Expected 9 folds, found {len(fold_files)}"
    )

print("\nNumber of folds:", len(fold_files))


# ==================================================
# 9. LOCATION-BASED CROSS-VALIDATION
# ==================================================

all_predictions = []
fold_metrics = []

for fold_file in fold_files:

    fold_number = int(fold_file.stem.split("_")[1])

    print("\n" + "=" * 55)
    print(f"PROCESSING FOLD {fold_number}")
    print("=" * 55)

    df = pd.read_csv(fold_file)

    train_df = df[df["partition"] == "train"].copy()
    test_df = df[df["partition"] == "test"].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Empty training or testing set in fold {fold_number}"
        )

    # ----------------------------------------------
    # Verify geographic separation
    # ----------------------------------------------

    train_locations = set(train_df["location_group"])
    test_locations = set(test_df["location_group"])

    if train_locations.intersection(test_locations):
        raise ValueError(
            f"Location leakage in fold {fold_number}"
        )

    held_out_location = test_df["location_group"].iloc[0]

    # ----------------------------------------------
    # Load spectra
    # ----------------------------------------------

    X_train = np.vstack([
        get_spectrum(name)
        for name in train_df["spectrum_name"]
    ])

    X_test = np.vstack([
        get_spectrum(name)
        for name in test_df["spectrum_name"]
    ])

    # ----------------------------------------------
    # Original training labels
    # ----------------------------------------------

    y_train_original = np.array([
        label_from_filename(
            actual_files[normalize_filename(name)]
        )
        for name in train_df["spectrum_name"]
    ])

    # Binary classifier labels
    y_train = np.array([
        binary_label(label)
        for label in y_train_original
    ])

    y_test = np.array([
        binary_label(
            label_from_filename(
                actual_files[normalize_filename(name)]
            )
        )
        for name in test_df["spectrum_name"]
    ])

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            f"Training data does not contain both classes in fold {fold_number}"
        )

    print("Held-out location:", held_out_location)
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Training classes:", dict(
        zip(*np.unique(y_train, return_counts=True))
    ))

    # ----------------------------------------------
    # Model 1: Ordinary PCA
    # ----------------------------------------------

    n_components = min(
        N_COMPONENTS,
        len(X_train) - 1,
        X_train.shape[1]
    )

    ordinary_pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    Z_train_ordinary = ordinary_pca.fit_transform(X_train)
    Z_test_ordinary = ordinary_pca.transform(X_test)

    ordinary_classifier = create_classifier()

    ordinary_classifier.fit(
        Z_train_ordinary,
        y_train
    )

    pred_ordinary = ordinary_classifier.predict(
        Z_test_ordinary
    )

    # ----------------------------------------------
    # Model 2: Mineral-aware PCA
    # ----------------------------------------------

    aware_pca = MineralAwarePCA(
        n_components=n_components
    )

    aware_pca.fit(
        X_train,
        y_train_original
    )

    Z_train_aware = aware_pca.transform(X_train)
    Z_test_aware = aware_pca.transform(X_test)

    aware_classifier = create_classifier()

    aware_classifier.fit(
        Z_train_aware,
        y_train
    )

    pred_aware = aware_classifier.predict(
        Z_test_aware
    )

    # ----------------------------------------------
    # Evaluate both models
    # ----------------------------------------------

    metrics_ordinary = calculate_metrics(
        y_test,
        pred_ordinary
    )

    metrics_aware = calculate_metrics(
        y_test,
        pred_aware
    )

    for method, predictions, metrics in [
        (
            "ordinary_pca",
            pred_ordinary,
            metrics_ordinary
        ),
        (
            "mineral_aware_pca",
            pred_aware,
            metrics_aware
        )
    ]:

        fold_metrics.append({
            "fold": fold_number,
            "held_out_location": held_out_location,
            "method": method,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            **metrics
        })

        for name, actual, predicted in zip(
            test_df["spectrum_name"],
            y_test,
            predictions
        ):

            all_predictions.append({
                "fold": fold_number,
                "held_out_location": held_out_location,
                "spectrum_name": name,
                "actual": actual,
                "predicted": predicted,
                "method": method
            })

        print(f"\n{method.upper()}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")


# ==================================================
# 10. SAVE FOLD METRICS
# ==================================================

metrics_df = pd.DataFrame(fold_metrics)

metrics_df.to_csv(
    OUTPUT_DIR / "fold_metrics.csv",
    index=False
)


# ==================================================
# 11. SAVE ALL HELD-OUT PREDICTIONS
# ==================================================

predictions_df = pd.DataFrame(all_predictions)

predictions_df.to_csv(
    OUTPUT_DIR / "location_cv_predictions.csv",
    index=False
)


# ==================================================
# 12. POOLED OUT-OF-FOLD EVALUATION
# ==================================================

summary_results = []

print("\n" + "=" * 60)
print("POOLED LOCATION-BASED EVALUATION")
print("=" * 60)

for method in [
    "ordinary_pca",
    "mineral_aware_pca"
]:

    subset = predictions_df[
        predictions_df["method"] == method
    ]

    y_true = subset["actual"].to_numpy()
    y_pred = subset["predicted"].to_numpy()

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    summary_results.append({
        "method": method,
        **metrics
    })

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_NAMES
    )

    cm_df = pd.DataFrame(
        cm,
        index=["actual_non_lithium", "actual_lithium"],
        columns=["predicted_non_lithium", "predicted_lithium"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{method}_confusion_matrix.csv"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        zero_division=0
    )

    print(f"\n{method.upper()}")
    print(report)

    print("Confusion matrix:")
    print(cm_df)


# ==================================================
# 13. SAVE FINAL COMPARISON
# ==================================================

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nAll evaluation files saved in:")
print(OUTPUT_DIR)
