# compare_pca_classifiers.py
#
# Compare Ordinary PCA and Mineral-Aware PCA with multiple classifiers.
# Evaluation: Leave-One-Location-Out cross-validation.
#
# Default spectral region: Full spectrum, 350–2500 nm.
# Optional region: SWIR, 1300–2500 nm.
#
# Outputs:
#   outputs/classifier_comparison/classifier_summary.csv
#   outputs/classifier_comparison/fold_results.csv
#   outputs/classifier_comparison/predictions.csv
#   outputs/classifier_comparison/loading_errors.csv

from pathlib import Path
import argparse
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_METADATA = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Spectra_list_complete_fixed.xlsx"
)

RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Lab spectra"
    / "Raw spectra"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "classifier_comparison"

WAVELENGTH_GRID = np.arange(350, 2501, 1, dtype=float)

# Mineral-aware weighting: 75% variance + 25% Fisher score.
FIXED_ALPHA = 0.75

RANDOM_STATE = 42


# ------------------------------------------------------------
# 1. Filename and metadata matching
# ------------------------------------------------------------

def normalize_name(value):
    """Normalize filenames and metadata names for matching."""
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    for extension in [".txt", ".sr", ".asd"]:
        value = value.replace(extension, "")

    return re.sub(r"[^a-z0-9]", "", value)


def find_metadata_columns(metadata):
    """Find spectrum-name and location columns."""
    columns = {
        str(column).strip().lower(): column
        for column in metadata.columns
    }

    name_column = None
    location_column = None

    for key, original in columns.items():
        if key in ["spectrum name", "spectrum", "filename", "file name"]:
            name_column = original
            break

    for key, original in columns.items():
        if key in ["location", "locality", "site"]:
            location_column = original
            break

    return name_column, location_column


def load_metadata(metadata_path):
    """Read workbook sheets and collect spectrum-location records."""
    excel = pd.ExcelFile(metadata_path)

    records = []

    for sheet_name in excel.sheet_names:
        try:
            df = pd.read_excel(
                metadata_path,
                sheet_name=sheet_name
            )
        except Exception:
            continue

        name_col, location_col = find_metadata_columns(df)

        if name_col is None or location_col is None:
            continue

        for _, row in df.iterrows():
            spectrum_name = row.get(name_col)
            location = row.get(location_col)

            if pd.isna(spectrum_name) or pd.isna(location):
                continue

            normalized = normalize_name(spectrum_name)

            if normalized:
                records.append({
                    "normalized_name": normalized,
                    "spectrum_name": str(spectrum_name),
                    "location": str(location).strip(),
                    "sheet": sheet_name,
                })

    if not records:
        raise ValueError(
            "Could not find spectrum-name and location columns "
            "in the metadata workbook."
        )

    return pd.DataFrame(records).drop_duplicates()


def match_location(filename, metadata):
    """Match a raw filename to one metadata location."""
    target = normalize_name(filename)

    exact = metadata[
        metadata["normalized_name"] == target
    ]

    if len(exact) == 1:
        return exact.iloc[0]["location"]

    if len(exact) > 1:
        locations = exact["location"].dropna().unique()

        if len(locations) == 1:
            return locations[0]

        return None

    # Fallback: allow a sufficiently long filename containment match.
    candidates = metadata[
        metadata["normalized_name"].apply(
            lambda name: (
                len(name) >= 8
                and (
                    name in target
                    or target in name
                )
            )
        )
    ]

    if len(candidates) == 1:
        return candidates.iloc[0]["location"]

    if len(candidates) > 1:
        locations = candidates["location"].dropna().unique()

        if len(locations) == 1:
            return locations[0]

    return None


# ------------------------------------------------------------
# 2. Spectrum reader
# ------------------------------------------------------------

def read_spectrum(filepath):
    """
    Read ASD or SR-6500 reflectance spectrum.

    SR-6500 reflectance is stored in percent and divided by 100.
    ASD reflectance is retained as a fraction.
    """
    lines = filepath.read_text(
        encoding="utf-8",
        errors="ignore"
    ).splitlines()

    header_index = None
    instrument = None
    conversion = "none"

    for i, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()

        if re.match(r"^wvl\s+reflect(?:ance)?\.?\s*%", low):
            header_index = i
            instrument = "SR-6500"
            conversion = "percent_to_fraction"
            break

        if re.match(
            r"^wavelength\s+(?!range\b)[^\s:]+(?:\s|$)",
            low
        ):
            header_index = i
            instrument = "ASD"
            conversion = "none"
            break

    if header_index is None:
        raise ValueError("Could not identify spectrum header.")

    numeric_rows = []

    number_pattern = re.compile(
        r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    )

    for line in lines[header_index + 1:]:
        values = number_pattern.findall(line)

        if len(values) < 2:
            continue

        try:
            wavelength = float(values[0])
            reflectance = float(values[1])
        except ValueError:
            continue

        if 300 <= wavelength <= 2600:
            numeric_rows.append((wavelength, reflectance))

    if len(numeric_rows) < 100:
        raise ValueError(
            f"Insufficient spectral data rows: {len(numeric_rows)}"
        )

    data = np.asarray(numeric_rows, dtype=float)

    wavelength = data[:, 0]
    reflectance = data[:, 1]

    if conversion == "percent_to_fraction":
        reflectance = reflectance / 100.0

    # Sort and remove duplicate wavelength values.
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    reflectance = reflectance[order]

    wavelength, unique_indices = np.unique(
        wavelength,
        return_index=True
    )
    reflectance = reflectance[unique_indices]

    # Interpolate to the common 1 nm grid.
    valid = (
        np.isfinite(wavelength)
        & np.isfinite(reflectance)
    )

    wavelength = wavelength[valid]
    reflectance = reflectance[valid]

    if len(wavelength) < 100:
        raise ValueError("Too few valid wavelength values.")

    interpolated = np.interp(
        WAVELENGTH_GRID,
        wavelength,
        reflectance
    )

    return interpolated, instrument


# ------------------------------------------------------------
# 3. SNV preprocessing
# ------------------------------------------------------------

def apply_snv(X):
    """Standard Normal Variate for each individual spectrum."""
    means = np.mean(X, axis=1, keepdims=True)
    stds = np.std(X, axis=1, keepdims=True)

    stds[stds < 1e-12] = 1.0

    return (X - means) / stds


# ------------------------------------------------------------
# 4. Mineral-aware wavelength weights
# ------------------------------------------------------------

def minmax_normalize(values):
    values = np.asarray(values, dtype=float)

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum < 1e-12:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)


def calculate_mineral_weights(X_train, y_train, alpha=FIXED_ALPHA):
    """
    Calculate wavelength weights from training data only.

    alpha = 0.75:
        75% variance score
        25% Fisher discrimination score
    """
    variance_score = np.var(X_train, axis=0)

    class_0 = X_train[y_train == 0]
    class_1 = X_train[y_train == 1]

    if len(class_0) == 0 or len(class_1) == 0:
        raise ValueError(
            "Both classes are required to calculate Fisher weights."
        )

    mean_0 = np.mean(class_0, axis=0)
    mean_1 = np.mean(class_1, axis=0)

    var_0 = np.var(class_0, axis=0)
    var_1 = np.var(class_1, axis=0)

    fisher_score = (
        (mean_1 - mean_0) ** 2
        / (var_0 + var_1 + 1e-10)
    )

    variance_norm = minmax_normalize(variance_score)
    fisher_norm = minmax_normalize(fisher_score)

    combined = (
        alpha * variance_norm
        + (1.0 - alpha) * fisher_norm
    )

    # Scale weights to a controlled range.
    weights = 0.25 + 3.75 * minmax_normalize(combined)

    # Normalize average weight to 1.
    weights = weights / np.mean(weights)

    return weights


# ------------------------------------------------------------
# 5. PCA feature extraction
# ------------------------------------------------------------

def fit_pca_features(
    X_train,
    X_test,
    y_train,
    components,
    method
):
    """
    Fit PCA using training data only.
    Transform both training and test data.
    """
    if method == "ordinary":
        train_input = X_train
        test_input = X_test

    elif method == "mineral_aware":
        weights = calculate_mineral_weights(
            X_train,
            y_train,
            alpha=FIXED_ALPHA
        )

        sqrt_weights = np.sqrt(weights)

        train_input = X_train * sqrt_weights
        test_input = X_test * sqrt_weights

    else:
        raise ValueError(f"Unknown PCA method: {method}")

    n_components = min(
        components,
        train_input.shape[1],
        train_input.shape[0] - 1
    )

    if n_components < 1:
        raise ValueError("Not enough training samples for PCA.")

    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_features = pca.fit_transform(train_input)
    test_features = pca.transform(test_input)

    return train_features, test_features


# ------------------------------------------------------------
# 6. Classifier definitions
# ------------------------------------------------------------

def get_classifiers(y_train):
    """Create classifiers for one training fold."""
    classifiers = {
        "RBF_SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Extra_Trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Logistic_Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
    }

    # XGBoost is optional.
    try:
        from xgboost import XGBClassifier

        negatives = np.sum(y_train == 0)
        positives = np.sum(y_train == 1)

        scale_pos_weight = (
            negatives / positives
            if positives > 0
            else 1.0
        )

        classifiers["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    except ImportError:
        pass

    return classifiers


# ------------------------------------------------------------
# 7. Metrics
# ------------------------------------------------------------

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ------------------------------------------------------------
# 8. Load dataset
# ------------------------------------------------------------

def load_dataset(metadata_path):
    metadata = load_metadata(metadata_path)

    X = []
    y = []
    groups = []
    filenames = []
    instruments = []
    errors = []

    for category in ["L", "TA"]:
        folder = RAW_ROOT / category

        if not folder.exists():
            raise FileNotFoundError(
                f"Required folder not found: {folder}"
            )

        files = sorted([
            path for path in folder.iterdir()
            if path.is_file()
        ])

        for filepath in files:
            try:
                location = match_location(
                    filepath.name,
                    metadata
                )

                if not location:
                    raise ValueError("Missing location metadata.")

                spectrum, instrument = read_spectrum(filepath)

                if not np.all(np.isfinite(spectrum)):
                    raise ValueError("Non-finite reflectance values.")

                X.append(spectrum)

                # L = confirmed lithium reference.
                # TA = training-area pegmatite reference.
                y.append(1 if category == "L" else 0)

                groups.append(location)
                filenames.append(filepath.name)
                instruments.append(instrument)

            except Exception as exc:
                errors.append({
                    "category": category,
                    "filename": filepath.name,
                    "error": str(exc)
                })

    if not X:
        raise RuntimeError("No usable spectra were loaded.")

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        np.asarray(groups),
        filenames,
        instruments,
        errors
    )


# ------------------------------------------------------------
# 9. Run experiment
# ------------------------------------------------------------

def run_experiment(args):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print("PCA + CLASSIFIER COMPARISON")
    print("=" * 75)

    print(f"Project folder : {PROJECT_ROOT}")
    print(f"Metadata       : {args.metadata}")
    print(f"Spectral region: {args.region}")
    print(f"PCA components : {args.components}")
    print(f"Mineral alpha  : {FIXED_ALPHA:.2f}")

    X, y, groups, filenames, instruments, errors = load_dataset(
        Path(args.metadata)
    )

    # Select spectral region.
    if args.region == "full":
        region_mask = (
            (WAVELENGTH_GRID >= 350)
            & (WAVELENGTH_GRID <= 2500)
        )

    elif args.region == "swir":
        region_mask = (
            (WAVELENGTH_GRID >= 1300)
            & (WAVELENGTH_GRID <= 2500)
        )

    else:
        raise ValueError("Region must be 'full' or 'swir'.")

    selected_wavelengths = WAVELENGTH_GRID[region_mask]

    X = X[:, region_mask]

    # Apply SNV after selecting the region.
    X = apply_snv(X)

    print("\nDATASET SUMMARY")
    print("-" * 75)
    print(f"Usable spectra       : {len(X)}")
    print(f"Confirmed L spectra  : {np.sum(y == 1)}")
    print(f"Training-area spectra: {np.sum(y == 0)}")
    print(f"Unique locations     : {len(np.unique(groups))}")
    print(f"Selected bands       : {X.shape[1]}")
    print(f"Wavelength range     : {selected_wavelengths[0]:.0f}–"
          f"{selected_wavelengths[-1]:.0f} nm")
    print(f"ASD spectra          : {instruments.count('ASD')}")
    print(f"SR-6500 spectra      : {instruments.count('SR-6500')}")
    print(f"Loading errors       : {len(errors)}")

    if errors:
        print("\nLoading warnings:")
        for item in errors[:10]:
            print(
                f"  {item['filename']}: {item['error']}"
            )

        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more.")

    logo = LeaveOneGroupOut()

    fold_rows = []
    prediction_rows = []

    pca_methods = [
        ("Ordinary_PCA", "ordinary"),
        ("Mineral_Aware_PCA", "mineral_aware"),
    ]

    classifiers_available = None

    print("\nRUNNING LOCATION-HELD-OUT CROSS-VALIDATION")
    print("-" * 75)

    for fold_number, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups),
        start=1
    ):
        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        test_location = groups[test_idx][0]

        if len(np.unique(y_train)) < 2:
            print(
                f"Skipping fold {fold_number}: "
                "training data contains only one class."
            )
            continue

        print(
            f"\nFold {fold_number}/{len(np.unique(groups))}: "
            f"{test_location} "
            f"(train={len(train_idx)}, test={len(test_idx)})"
        )

        for method_label, method_key in pca_methods:
            try:
                train_features, test_features = fit_pca_features(
                    X_train,
                    X_test,
                    y_train,
                    args.components,
                    method_key
                )

            except Exception as exc:
                print(
                    f"  PCA failed for {method_label}: {exc}"
                )
                continue

            # Scaling is fitted only on training PCA features.
            scaler = StandardScaler()

            train_features = scaler.fit_transform(train_features)
            test_features = scaler.transform(test_features)

            classifiers = get_classifiers(y_train)

            if classifiers_available is None:
                classifiers_available = list(classifiers.keys())

                if "XGBoost" not in classifiers_available:
                    print(
                        "  XGBoost not installed; it will be skipped."
                    )

            for classifier_name, classifier in classifiers.items():
                try:
                    classifier.fit(train_features, y_train)
                    predictions = classifier.predict(test_features)

                    metrics = calculate_metrics(
                        y_test,
                        predictions
                    )

                    fold_rows.append({
                        "fold": fold_number,
                        "location": test_location,
                        "pca_method": method_label,
                        "classifier": classifier_name,
                        "train_samples": len(train_idx),
                        "test_samples": len(test_idx),
                        **metrics
                    })

                    for local_index, global_index in enumerate(test_idx):
                        prediction_rows.append({
                            "filename": filenames[global_index],
                            "location": groups[global_index],
                            "true_label": int(y_test[local_index]),
                            "predicted_label": int(
                                predictions[local_index]
                            ),
                            "pca_method": method_label,
                            "classifier": classifier_name,
                            "instrument": instruments[global_index],
                            "fold": fold_number
                        })

                except Exception as exc:
                    print(
                        f"  {classifier_name} failed "
                        f"({method_label}): {exc}"
                    )

    # --------------------------------------------------------
    # 10. Save results
    # --------------------------------------------------------

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.DataFrame(prediction_rows)
    error_df = pd.DataFrame(errors)

    if fold_df.empty:
        raise RuntimeError(
            "No classifier results were generated. "
            "Check loading and metadata errors."
        )

    summary_rows = []

    for (method, classifier_name), subset in prediction_df.groupby(
        ["pca_method", "classifier"]
    ):
        y_true = subset["true_label"].to_numpy()
        y_pred = subset["predicted_label"].to_numpy()

        metrics = calculate_metrics(y_true, y_pred)

        summary_rows.append({
            "pca_method": method,
            "classifier": classifier_name,
            "spectral_region": args.region,
            "components": args.components,
            "samples": len(subset),
            "locations": subset["location"].nunique(),
            **metrics
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        ["f1", "balanced_accuracy"],
        ascending=False
    )

    summary_path = OUTPUT_ROOT / "classifier_summary.csv"
    fold_path = OUTPUT_ROOT / "fold_results.csv"
    prediction_path = OUTPUT_ROOT / "predictions.csv"
    error_path = OUTPUT_ROOT / "loading_errors.csv"

    summary_df.to_csv(summary_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    prediction_df.to_csv(prediction_path, index=False)
    error_df.to_csv(error_path, index=False)

    # --------------------------------------------------------
    # 11. Terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("FINAL POOLED CLASSIFIER RESULTS")
    print("=" * 100)

    display_columns = [
        "pca_method",
        "classifier",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "FP",
        "FN"
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("BEST RESULT FOR EACH PCA METHOD")
    print("=" * 75)

    for method in summary_df["pca_method"].unique():
        best = (
            summary_df[summary_df["pca_method"] == method]
            .sort_values("f1", ascending=False)
            .iloc[0]
        )

        print(f"\n{method}")
        print(f"  Best classifier : {best['classifier']}")
        print(f"  F1 score        : {best['f1']:.4f}")
        print(f"  Balanced accuracy: {best['balanced_accuracy']:.4f}")
        print(f"  Precision       : {best['precision']:.4f}")
        print(f"  Recall          : {best['recall']:.4f}")
        print(f"  False positives : {int(best['FP'])}")
        print(f"  False negatives : {int(best['FN'])}")

    # Direct comparison for each classifier.
    print("\n" + "=" * 75)
    print("MINERAL-AWARE PCA F1 CHANGE VS ORDINARY PCA")
    print("=" * 75)

    for classifier_name in summary_df["classifier"].unique():
        ordinary = summary_df[
            (summary_df["classifier"] == classifier_name)
            & (summary_df["pca_method"] == "Ordinary_PCA")
        ]

        aware = summary_df[
            (summary_df["classifier"] == classifier_name)
            & (summary_df["pca_method"] == "Mineral_Aware_PCA")
        ]

        if len(ordinary) == 1 and len(aware) == 1:
            ordinary_f1 = ordinary.iloc[0]["f1"]
            aware_f1 = aware.iloc[0]["f1"]
            delta = aware_f1 - ordinary_f1

            print(
                f"{classifier_name:22s}: "
                f"Ordinary={ordinary_f1:.4f}, "
                f"Aware={aware_f1:.4f}, "
                f"Delta={delta:+.4f}"
            )

    print("\nOUTPUT FILES")
    print("-" * 75)
    print(f"Summary     : {summary_path}")
    print(f"Fold results: {fold_path}")
    print(f"Predictions : {prediction_path}")
    print(f"Load errors : {error_path}")

    print("\nExperiment completed.")


# ------------------------------------------------------------
# 12. Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare PCA methods and classifiers."
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=str(DEFAULT_METADATA),
        help="Path to the metadata Excel workbook."
    )

    parser.add_argument(
        "--components",
        type=int,
        default=10,
        help="Number of PCA components."
    )

    parser.add_argument(
        "--region",
        choices=["full", "swir"],
        default="full",
        help="Spectral region: full or swir."
    )

    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()