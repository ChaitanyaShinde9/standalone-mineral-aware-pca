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
)

# Use the existing, tested spectrum reader and mineral-aware PCA.
# Keep run_experiment.py in the project root.
from run_experiment import read_spectrum, label_from_filename, MineralAwarePCA


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/reference_spectra")
FOLD_DIR = Path("outputs/location_folds")
METADATA_FILE = Path(
    "outputs/three_category_evaluation/three_category_metadata.csv"
)
OUTPUT_DIR = Path("outputs/three_category_evaluation")

N_COMPONENTS = 10
RANDOM_STATE = 42
N_ESTIMATORS = 300

# Compare the full spectrum with the best-performing region
# from the previous experiment.
REGIONS = {
    "full_spectrum": (350, 2500),
    "visible_nir": (350, 1300),
}

PART_A_CATEGORIES = {
    "confirmed_lithium",
    "training_area_pegmatite",
}
PART_B_CATEGORY = "spectral_confuser"


# ============================================================
# HELPERS
# ============================================================

def normalize_name(value):
    name = Path(str(value)).name.strip().lower()

    if name.endswith(".txt"):
        name = name[:-4]

    # Correct the known typo in the metadata and fold filenames.
    filename_corrections = {
        "ta.g.453_a1.02248.sr": "ta.g.453_a1.0248.sr"
    }

    return filename_corrections.get(name, name)

def binary_category(category):
    if category == "confirmed_lithium":
        return "lithium"
    if category == "training_area_pegmatite":
        return "training_area_pegmatite"
    raise ValueError(f"Unexpected Part A category: {category}")


def create_classifier():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )


def calculate_part_a_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ta_mask = y_true == "training_area_pegmatite"
    li_mask = y_true == "lithium"

    return {
        "samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "lithium_precision": precision_score(
            y_true, y_pred, pos_label="lithium", zero_division=0
        ),
        "lithium_recall": recall_score(
            y_true, y_pred, pos_label="lithium", zero_division=0
        ),
        "lithium_f1": f1_score(
            y_true, y_pred, pos_label="lithium", zero_division=0
        ),
        "training_area_pegmatite_fpr": (
            float(np.mean(y_pred[ta_mask] == "lithium"))
            if np.any(ta_mask) else np.nan
        ),
        "training_area_pegmatite_count": int(ta_mask.sum()),
        "confirmed_lithium_count": int(li_mask.sum()),
    }


def calculate_confuser_metrics(y_pred):
    y_pred = np.asarray(y_pred)
    return {
        "spectral_confuser_samples": len(y_pred),
        "spectral_confuser_predicted_lithium": int(
            np.sum(y_pred == "lithium")
        ),
        "spectral_confuser_predicted_non_lithium": int(
            np.sum(y_pred != "lithium")
        ),
        "spectral_confuser_false_positive_rate": float(
            np.mean(y_pred == "lithium")
        ),
    }


def fit_and_predict(method, X_train, X_test, y_train_binary,
                    y_train_original, n_components):
    if method == "ordinary_pca":
        pca = PCA(
            n_components=n_components,
            svd_solver="full",
        )
        Z_train = pca.fit_transform(X_train)
        Z_test = pca.transform(X_test)
    elif method == "mineral_aware_pca":
        pca = MineralAwarePCA(n_components=n_components)
        pca.fit(X_train, y_train_original)
        Z_train = pca.transform(X_train)
        Z_test = pca.transform(X_test)
    else:
        raise ValueError(f"Unknown method: {method}")

    classifier = create_classifier()
    classifier.fit(Z_train, y_train_binary)
    return classifier.predict(Z_test)


# ============================================================
# 1. VALIDATE METADATA AND INDEX SPECTRUM FILES
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_FILE}\n"
        "Place three_category_metadata.csv in "
        "outputs/three_category_evaluation/."
    )

metadata = pd.read_csv(METADATA_FILE)

required_columns = {"filename", "category", "location"}
missing = required_columns - set(metadata.columns)
if missing:
    raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

metadata["file_key"] = metadata["filename"].map(normalize_name)

if metadata["file_key"].duplicated().any():
    duplicated = metadata.loc[
        metadata["file_key"].duplicated(False), "filename"
    ].tolist()
    raise ValueError(f"Duplicate metadata filenames: {duplicated[:10]}")

expected_counts = {
    "confirmed_lithium": 84,
    "training_area_pegmatite": 196,
    "spectral_confuser": 60,
}
actual_counts = metadata["category"].value_counts().to_dict()

for category, expected in expected_counts.items():
    actual = actual_counts.get(category, 0)
    if actual != expected:
        raise ValueError(
            f"Expected {expected} {category} records, found {actual}"
        )

print("\nTHREE-CATEGORY DATASET")
print(metadata["category"].value_counts().to_string())

actual_files = {}
for path in DATA_DIR.rglob("*.txt"):
    if path.name.lower() == "readme.txt":
        continue
    key = normalize_name(path.name)
    if key in actual_files:
        raise ValueError(f"Duplicate spectrum file: {path.name}")
    actual_files[key] = path

missing_spectra = sorted(set(metadata["file_key"]) - set(actual_files))
if missing_spectra:
    raise FileNotFoundError(
        f"{len(missing_spectra)} metadata spectra were not found. "
        f"Examples: {missing_spectra[:10]}"
    )

print("\nActual spectrum files indexed:", len(actual_files))
print("Metadata spectra matched:", len(metadata))


# Cache all required spectra and verify a common wavelength grid.
spectrum_cache = {}
wavelengths = None


def get_spectrum(file_key):
    global wavelengths

    if file_key not in spectrum_cache:
        path = actual_files[file_key]
        wl, reflectance = read_spectrum(path)

        if wavelengths is None:
            wavelengths = wl
        elif not np.array_equal(wavelengths, wl):
            raise ValueError(
                f"Wavelength grid mismatch in {path.name}"
            )

        spectrum_cache[file_key] = reflectance

    return spectrum_cache[file_key]


# ============================================================
# 2. PREPARE PART A AND PART B
# ============================================================

part_a = metadata[
    metadata["category"].isin(PART_A_CATEGORIES)
].copy()

part_b = metadata[
    metadata["category"] == PART_B_CATEGORY
].copy()

if len(part_a) != 280 or len(part_b) != 60:
    raise ValueError(
        f"Unexpected split: Part A={len(part_a)}, Part B={len(part_b)}"
    )

# Original subtype labels are used only to calculate mineral-aware
# wavelength weights during training. Evaluation labels come from
# the workbook category, not from filename assumptions.
part_a["original_mineral_label"] = part_a["filename"].map(
    lambda name: label_from_filename(actual_files[normalize_name(name)])
)
part_a["binary_label"] = part_a["category"].map(binary_category)

X_part_b_full = np.vstack([
    get_spectrum(key) for key in part_b["file_key"]
])

print("\nPart A samples:", len(part_a))
print("Part B spectral-confuser samples:", len(part_b))


# ============================================================
# 3. PART A: NINE-FOLD LOCATION-HELD-OUT EVALUATION
# ============================================================

fold_paths = sorted(
    [
        p for p in FOLD_DIR.glob("fold_*.csv")
        if re.fullmatch(r"fold_\d+", p.stem)
    ],
    key=lambda p: int(p.stem.split("_")[1]),
)

if len(fold_paths) != 9:
    raise ValueError(
        f"Expected 9 location folds, found {len(fold_paths)}"
    )

fold_metrics = []
part_a_predictions = []
test_seen = []

for fold_path in fold_paths:
    fold_number = int(fold_path.stem.split("_")[1])
    fold_df = pd.read_csv(fold_path)

    train_df = fold_df[fold_df["partition"] == "train"].copy()
    test_df = fold_df[fold_df["partition"] == "test"].copy()

    train_df["file_key"] = train_df["spectrum_name"].map(normalize_name)
    test_df["file_key"] = test_df["spectrum_name"].map(normalize_name)

    # Join workbook categories. This explicitly excludes SC from Part A.
    train_df = train_df.merge(
        part_a[["file_key", "category", "original_mineral_label",
                "binary_label"]],
        on="file_key",
        how="inner",
        validate="one_to_one",
    )
    test_df = test_df.merge(
        part_a[["file_key", "category", "original_mineral_label",
                "binary_label"]],
        on="file_key",
        how="inner",
        validate="one_to_one",
    )

    if train_df.empty or test_df.empty:
        raise ValueError(f"Empty Part A partition in fold {fold_number}")

    train_locations = set(train_df["location_group"].astype(str))
    test_locations = set(test_df["location_group"].astype(str))
    if train_locations.intersection(test_locations):
        raise ValueError(f"Location leakage in fold {fold_number}")

    X_train_full = np.vstack([
        get_spectrum(key) for key in train_df["file_key"]
    ])
    X_test_full = np.vstack([
        get_spectrum(key) for key in test_df["file_key"]
    ])

    y_train = train_df["binary_label"].to_numpy()
    y_test = test_df["binary_label"].to_numpy()
    y_train_original = train_df["original_mineral_label"].to_numpy()

    if set(y_train) != {"lithium", "training_area_pegmatite"}:
        raise ValueError(
            f"Fold {fold_number} training data lacks one Part A category"
        )

    held_out_location = str(test_df["location_group"].iloc[0])
    test_seen.extend(test_df["file_key"].tolist())

    print(
        f"\nFold {fold_number}: {held_out_location} | "
        f"train={len(train_df)}, test={len(test_df)}"
    )

    for region_name, (low, high) in REGIONS.items():
        band_mask = (wavelengths >= low) & (wavelengths <= high)
        X_train = X_train_full[:, band_mask]
        X_test = X_test_full[:, band_mask]

        n_components = min(
            N_COMPONENTS, len(X_train) - 1, X_train.shape[1]
        )

        for method in ("ordinary_pca", "mineral_aware_pca"):
            predictions = fit_and_predict(
                method,
                X_train,
                X_test,
                y_train,
                y_train_original,
                n_components,
            )

            metrics = calculate_part_a_metrics(y_test, predictions)
            fold_metrics.append({
                "fold": fold_number,
                "held_out_location": held_out_location,
                "region": region_name,
                "method": method,
                "components": n_components,
                **metrics,
            })

            for (_, row), actual, predicted in zip(
                test_df.iterrows(), y_test, predictions
            ):
                part_a_predictions.append({
                    "fold": fold_number,
                    "held_out_location": held_out_location,
                    "spectrum_name": row["spectrum_name"],
                    "category": row["category"],
                    "actual": actual,
                    "predicted": predicted,
                    "region": region_name,
                    "method": method,
                })

# Each Part A spectrum must appear exactly once as held-out data.
if len(test_seen) != 280 or len(set(test_seen)) != 280:
    raise ValueError(
        "The nine folds do not hold out each of the 280 Part A spectra "
        "exactly once. Check fold membership and metadata matching."
    )


# ============================================================
# 4. PART A: POOLED OUT-OF-FOLD METRICS
# ============================================================

fold_metrics_df = pd.DataFrame(fold_metrics)
predictions_df = pd.DataFrame(part_a_predictions)

pooled_rows = []
for region_name in REGIONS:
    for method in ("ordinary_pca", "mineral_aware_pca"):
        subset = predictions_df[
            (predictions_df["region"] == region_name)
            & (predictions_df["method"] == method)
        ]
        metrics = calculate_part_a_metrics(
            subset["actual"].to_numpy(),
            subset["predicted"].to_numpy(),
        )
        pooled_rows.append({
            "region": region_name,
            "method": method,
            **metrics,
        })

        cm = confusion_matrix(
            subset["actual"],
            subset["predicted"],
            labels=["training_area_pegmatite", "lithium"],
        )
        pd.DataFrame(
            cm,
            index=[
                "actual_training_area_pegmatite",
                "actual_confirmed_lithium",
            ],
            columns=[
                "predicted_training_area_pegmatite",
                "predicted_lithium",
            ],
        ).to_csv(
            OUTPUT_DIR / f"part_a_confusion_{region_name}_{method}.csv"
        )

pooled_df = pd.DataFrame(pooled_rows)


# ============================================================
# 5. PART B: SPECTRAL-CONFUSION CHALLENGE
# ============================================================

# Train each model on all 280 Part A samples. The 60 SC samples
# are never used for fitting PCA, calculating weights, or training RF.
part_b_rows = []
part_b_predictions = []

X_part_a_full = np.vstack([
    get_spectrum(key) for key in part_a["file_key"]
])
y_part_a = part_a["binary_label"].to_numpy()
y_part_a_original = part_a["original_mineral_label"].to_numpy()

for region_name, (low, high) in REGIONS.items():
    band_mask = (wavelengths >= low) & (wavelengths <= high)
    X_train = X_part_a_full[:, band_mask]
    X_test = X_part_b_full[:, band_mask]

    n_components = min(
        N_COMPONENTS, len(X_train) - 1, X_train.shape[1]
    )

    for method in ("ordinary_pca", "mineral_aware_pca"):
        predictions = fit_and_predict(
            method,
            X_train,
            X_test,
            y_part_a,
            y_part_a_original,
            n_components,
        )

        metrics = calculate_confuser_metrics(predictions)
        part_b_rows.append({
            "region": region_name,
            "method": method,
            "training_samples": len(part_a),
            **metrics,
        })

        for (_, row), predicted in zip(
            part_b.iterrows(), predictions
        ):
            part_b_predictions.append({
                "spectrum_name": row["filename"],
                "location": row["location"],
                "category": "spectral_confuser",
                "predicted": predicted,
                "region": region_name,
                "method": method,
            })


# ============================================================
# 6. SAVE RESULTS
# ============================================================

part_b_metrics_df = pd.DataFrame(part_b_rows)
part_b_predictions_df = pd.DataFrame(part_b_predictions)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "part_a_location_metrics.csv", index=False
)
predictions_df.to_csv(
    OUTPUT_DIR / "part_a_predictions.csv", index=False
)
part_b_metrics_df.to_csv(
    OUTPUT_DIR / "part_b_confusion_metrics.csv", index=False
)
part_b_predictions_df.to_csv(
    OUTPUT_DIR / "part_b_predictions.csv", index=False
)

# Combined comparison table, keeping the two evaluation tasks distinct.
comparison_rows = []
for _, row in pooled_df.iterrows():
    comparison_rows.append({
        "evaluation": "part_a_location_held_out",
        "region": row["region"],
        "method": row["method"],
        "samples": row["samples"],
        "lithium_precision": row["lithium_precision"],
        "lithium_recall": row["lithium_recall"],
        "lithium_f1": row["lithium_f1"],
        "training_area_pegmatite_fpr":
            row["training_area_pegmatite_fpr"],
        "spectral_confuser_fpr": np.nan,
    })

for _, row in part_b_metrics_df.iterrows():
    comparison_rows.append({
        "evaluation": "part_b_spectral_confusion",
        "region": row["region"],
        "method": row["method"],
        "samples": row["spectral_confuser_samples"],
        "lithium_precision": np.nan,
        "lithium_recall": np.nan,
        "lithium_f1": np.nan,
        "training_area_pegmatite_fpr": np.nan,
        "spectral_confuser_fpr":
            row["spectral_confuser_false_positive_rate"],
    })

final_comparison_df = pd.DataFrame(comparison_rows)
final_comparison_df.to_csv(
    OUTPUT_DIR / "final_model_comparison.csv", index=False
)

print("\n" + "=" * 75)
print("PART A — POOLED LOCATION-HELD-OUT RESULTS")
print("=" * 75)
print(pooled_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n" + "=" * 75)
print("PART B — SPECTRAL-CONFUSION CHALLENGE")
print("=" * 75)
print(part_b_metrics_df.to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))

print("\nSaved results in:", OUTPUT_DIR)
print("Part A: 280 spectra, each held out exactly once.")
print("Part B: 60 spectral-confuser spectra, held out from all training.")
