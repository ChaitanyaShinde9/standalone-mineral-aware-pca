
"""
OPTIMIZE MINERAL-AWARE PCA WEIGHTS
==================================

Purpose:
    Find a suitable balance between wavelength variance and Fisher scores.

Methods:
    Ordinary PCA baseline
    100% variance / 0% Fisher
     75% variance / 25% Fisher
     50% variance / 50% Fisher
     25% variance / 75% Fisher
      0% variance / 100% Fisher

Validation:
    Nested Leave-One-Location-Out validation.

    Outer loop:
        Holds out one location for final evaluation.

    Inner loop:
        Selects the best alpha using only the outer training locations.

    Weight calculation:
        Uses only the training split in each fold.

Classes:
    L  = confirmed lithium reference spectra (positive class)
    TA = training-area / pegmatite spectra (negative class)
    SC = excluded from binary model training and evaluation

Outputs:
    outputs/weight_optimization/
        optimization_summary.csv
        outer_fold_results.csv
        selected_alpha_per_fold.csv
        inner_tuning_results.csv
        loading_errors.csv

Example:
    python optimize_mineral_pca_weights.py ^
        --metadata "data/lithium_spectra/Database/Spectra_list_complete_fixed.xlsx" ^
        --components 10

"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATA = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"

DEFAULT_METADATA = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Spectra_list_complete_fixed.xlsx"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fixed_alpha_comparison"

WAVELENGTH_MIN = 350
WAVELENGTH_MAX = 2500

# 350, 351, ..., 2500 = 2151 bands
COMMON_WAVELENGTHS = np.arange(
    WAVELENGTH_MIN,
    WAVELENGTH_MAX + 1,
    1,
    dtype=float,
)

# alpha = proportion of variance score.
# 1-alpha = proportion of Fisher score.
ALPHAS = [1.00, 0.75, 0.50, 0.25, 0.00]

MIN_REFLECTANCE_POINTS = 100

WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0

RANDOM_STATE = 42


# ============================================================
# GENERAL UTILITIES
# ============================================================

def normalize_token(value):
    """Normalize filenames and workbook values for matching."""

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    # Remove common file extensions.
    value = re.sub(
        r"\.(txt|sr|asd|csv|xlsx|xls)$",
        "",
        value,
        flags=re.IGNORECASE,
    )

    # Keep only letters and digits.
    value = re.sub(r"[^a-z0-9]", "", value)

    return value


def parse_numeric_values(line):
    """Extract numeric values from a spectral data line."""

    parts = re.split(r"[,;\t ]+", line.strip())

    values = []

    for part in parts:
        if not part:
            continue

        try:
            values.append(float(part))
        except ValueError:
            continue

    return values


# ============================================================
# SPECTRUM READER
# ============================================================

def read_spectrum(file_path):
    """
    Read ASD or SR-6500 spectrum.

    SR-6500:
        Wvl Reflect. % header
        Reflectance is converted from percentage to fraction.

    ASD:
        Wavelength <sample name> header
        Reflectance is kept unchanged.
    """

    lines = file_path.read_text(
        encoding="latin-1",
        errors="ignore",
    ).splitlines()

    header_index = None
    instrument = None
    conversion = None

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
            low,
        ):
            header_index = i
            instrument = "ASD"
            conversion = "none"
            break

    if header_index is None:
        raise ValueError("Recognized spectral header not found")

    wavelengths = []
    reflectance = []

    for line in lines[header_index + 1:]:
        values = parse_numeric_values(line)

        if len(values) < 2:
            continue

        wavelength = values[0]
        reflect = values[1]

        if (
            250 <= wavelength <= 3000
            and np.isfinite(wavelength)
            and np.isfinite(reflect)
        ):
            wavelengths.append(wavelength)
            reflectance.append(reflect)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) < MIN_REFLECTANCE_POINTS:
        raise ValueError(
            f"Too few spectral values: {len(wavelengths)}"
        )

    # Sort wavelengths.
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    # Remove duplicate wavelength values.
    wavelengths, unique_indices = np.unique(
        wavelengths,
        return_index=True,
    )
    reflectance = reflectance[unique_indices]

    if conversion == "percent_to_fraction":
        reflectance = reflectance / 100.0

    if np.any(reflectance < 0):
        raise ValueError("Negative reflectance values detected")

    if not np.all(np.isfinite(reflectance)):
        raise ValueError("Non-finite reflectance values detected")

    # Retain the common spectral range.
    valid = (
        (wavelengths >= WAVELENGTH_MIN)
        & (wavelengths <= WAVELENGTH_MAX)
    )

    wavelengths = wavelengths[valid]
    reflectance = reflectance[valid]

    if len(wavelengths) < MIN_REFLECTANCE_POINTS:
        raise ValueError("Insufficient data in common wavelength range")

    # Interpolate onto the common 1-nm grid.
    interpolated = np.interp(
        COMMON_WAVELENGTHS,
        wavelengths,
        reflectance,
    )

    return interpolated, instrument


# ============================================================
# SPECTRAL PREPROCESSING
# ============================================================

def apply_snv(spectrum):
    """Standard Normal Variate normalization."""

    mean = np.mean(spectrum)
    std = np.std(spectrum)

    if std < 1e-12:
        raise ValueError("Spectrum has near-zero standard deviation")

    return (spectrum - mean) / std


# ============================================================
# METADATA / LOCATION MATCHING
# ============================================================

def load_metadata(metadata_path):
    """
    Load all workbook sheets.

    Location columns are detected using:
        location, locality, site

    Filename matching is performed against workbook cell values.
    """

    metadata_path = Path(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata workbook not found: {metadata_path}"
        )

    sheets = pd.read_excel(
        metadata_path,
        sheet_name=None,
    )

    records = []

    for sheet_name, df in sheets.items():

        if df.empty:
            continue

        location_columns = [
            col for col in df.columns
            if any(
                word in str(col).lower()
                for word in ["location", "locality", "site"]
            )
        ]

        if not location_columns:
            continue

        for _, row in df.iterrows():

            location = None

            for col in location_columns:
                value = row[col]

                if pd.notna(value) and str(value).strip():
                    location = str(value).strip()
                    break

            if not location:
                continue

            tokens = []

            for value in row.values:
                token = normalize_token(value)

                if len(token) >= 5:
                    tokens.append(token)

            records.append({
                "location": location,
                "tokens": set(tokens),
                "sheet": sheet_name,
            })

    if not records:
        raise ValueError(
            "No usable location metadata found. "
            "Expected a column containing location, locality or site."
        )

    return records


def find_location(file_path, metadata_records):
    """
    Match a spectrum filename against workbook row values.

    Ambiguous matches are rejected instead of guessing.
    """

    filename = normalize_token(file_path.name)
    stem = normalize_token(file_path.stem)

    candidates = set()

    for record in metadata_records:

        matched = False

        for token in record["tokens"]:

            if not token:
                continue

            if token == filename or token == stem:
                matched = True
                break

            # Permit a filename stem to contain a workbook sample ID,
            # but avoid very short tokens.
            if len(token) >= 8 and (
                token in filename or filename in token
            ):
                matched = True
                break

        if matched:
            candidates.add(record["location"])

    if len(candidates) == 1:
        return next(iter(candidates))

    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous location metadata: {sorted(candidates)}"
        )

    raise ValueError("Missing location")


# ============================================================
# DATASET DISCOVERY
# ============================================================


def find_class_directories(data_root):
    """
    Find the original RAW spectrum folders for L, TA and SC.

    Preferred locations:
        Lab spectra/Raw spectra/L
        Lab spectra/Raw spectra/TA
        Lab spectra/Raw spectra/SC

    Also supports:
        Field spectra/Raw/L
        Field spectra/Raw/TA

    Continuum-removed folders are deliberately excluded.
    """

    data_root = Path(data_root)

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_root}"
        )

    found = {}

    for class_name in ["L", "TA", "SC"]:

        matches = [
            path for path in data_root.rglob("*")
            if path.is_dir()
            and path.name.strip().upper() == class_name
            and "continuum removed" not in str(path).lower()
            and "continuum_removed" not in str(path).lower()
        ]

        if not matches:
            raise FileNotFoundError(
                f"Could not find raw folder for class: {class_name}"
            )

        def folder_score(folder):
            path_text = str(folder).lower()
            score = 0

            # Prefer original laboratory raw spectra.
            if "lab spectra" in path_text:
                score += 100

            if "raw spectra" in path_text:
                score += 100

            # Field spectra are a fallback.
            if "field spectra" in path_text:
                score += 20

            if folder.parent.name.lower() == "raw":
                score += 50

            # Prefer folders with recognized spectral files.
            file_count = sum(
                1 for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {".txt", ".sr", ".asd"}
            )

            return score, file_count

        selected = max(matches, key=folder_score)

        found[class_name] = selected

        print(
            f"Selected RAW {class_name} folder: {selected}"
        )

    return found



def load_dataset(data_root, metadata_records):
    """
    Load L, TA and SC.

    SC is retained for reporting but excluded from binary model fitting.
    """

    class_dirs = find_class_directories(data_root)

    X = []
    y = []
    groups = []
    instruments = []
    filenames = []
    errors = []

    class_counts = {
        "L": 0,
        "TA": 0,
        "SC": 0,
    }

    instrument_counts = {
        "ASD": 0,
        "SR-6500": 0,
    }

    for class_name in ["L", "TA", "SC"]:

        folder = class_dirs[class_name]

        files = sorted([
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".txt", ".sr", ".asd"}
        ])

        print(f"\nScanning {class_name}: {folder}")
        print(f"Files discovered: {len(files)}")

        for file_path in files:

            try:
                spectrum, instrument = read_spectrum(file_path)

                # Only L and TA are used in binary evaluation.
                if class_name == "SC":
                    class_counts["SC"] += 1
                    instrument_counts[instrument] += 1
                    continue

                location = find_location(
                    file_path,
                    metadata_records,
                )

                spectrum = apply_snv(spectrum)

                X.append(spectrum)

                # L = positive class, TA = negative class.
                y.append(1 if class_name == "L" else 0)

                groups.append(location)
                instruments.append(instrument)
                filenames.append(file_path.name)

                class_counts[class_name] += 1
                instrument_counts[instrument] += 1

            except Exception as exc:
                errors.append({
                    "file": str(file_path),
                    "error": str(exc),
                    "class": class_name,
                })

    if not X:
        raise ValueError("No usable L/TA spectra were loaded")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups, dtype=str)

    return (
        X,
        y,
        groups,
        instruments,
        filenames,
        class_counts,
        instrument_counts,
        errors,
    )


# ============================================================
# MINERAL-AWARE WAVELENGTH WEIGHTS
# ============================================================

def minmax_normalize(values):
    values = np.asarray(values, dtype=float)

    low = np.min(values)
    high = np.max(values)

    if high - low < 1e-12:
        return np.zeros_like(values)

    return (values - low) / (high - low)


def calculate_variance_score(X_train):
    """Calculate normalized wavelength variance."""

    variance = np.var(X_train, axis=0)

    return minmax_normalize(variance)


def calculate_fisher_score(X_train, y_train):
    """
    Binary Fisher score:

        (mean_L - mean_TA)^2
        --------------------------------
        variance_L + variance_TA

    Uses only the current training split.
    """

    X_lithium = X_train[y_train == 1]
    X_ta = X_train[y_train == 0]

    if len(X_lithium) == 0 or len(X_ta) == 0:
        raise ValueError(
            "Fisher score requires both classes in training data"
        )

    mean_lithium = np.mean(X_lithium, axis=0)
    mean_ta = np.mean(X_ta, axis=0)

    var_lithium = np.var(X_lithium, axis=0)
    var_ta = np.var(X_ta, axis=0)

    fisher = (
        (mean_lithium - mean_ta) ** 2
        / (var_lithium + var_ta + 1e-12)
    )

    return minmax_normalize(fisher)


def calculate_weights(X_train, y_train, alpha):
    """
    alpha:
        1.00 = variance only
        0.75 = 75% variance + 25% Fisher
        0.50 = equal balance
        0.25 = 25% variance + 75% Fisher
        0.00 = Fisher only
    """

    variance_score = calculate_variance_score(X_train)
    fisher_score = calculate_fisher_score(X_train, y_train)

    combined = (
        alpha * variance_score
        + (1.0 - alpha) * fisher_score
    )

    # Map scores to [0.25, 4.0].
    weights = (
        WEIGHT_MIN
        + combined * (WEIGHT_MAX - WEIGHT_MIN)
    )

    # Normalize average weight to 1.
    weights = weights / np.mean(weights)

    return weights


# ============================================================
# MODEL TRAINING / PREDICTION
# ============================================================

def fit_predict(
    X_train,
    y_train,
    X_test,
    components,
    alpha=None,
):
    """
    alpha=None:
        Ordinary PCA.

    alpha=float:
        Mineral-aware weighted PCA.
    """

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "Training split contains only one class"
        )

    if alpha is None:
        weights = np.ones(X_train.shape[1], dtype=float)
    else:
        weights = calculate_weights(
            X_train,
            y_train,
            alpha,
        )

    # Apply square root of wavelength weights.
    X_train_weighted = X_train * np.sqrt(weights)
    X_test_weighted = X_test * np.sqrt(weights)

    n_components = min(
        components,
        X_train_weighted.shape[0] - 1,
        X_train_weighted.shape[1],
    )

    if n_components < 1:
        raise ValueError("Not enough samples for PCA")

    pca = PCA(
        n_components=n_components,
        svd_solver="full",
    )

    train_pca = pca.fit_transform(X_train_weighted)
    test_pca = pca.transform(X_test_weighted)

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        ),
    )

    model.fit(train_pca, y_train)

    predictions = model.predict(test_pca)

    return predictions, pca.explained_variance_ratio_.sum()


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# INNER LOOP: SELECT ALPHA
# ============================================================

def tune_alpha_inner_cv(
    X_outer_train,
    y_outer_train,
    groups_outer_train,
    components,
    outer_fold,
):
    """
    Evaluate each alpha using inner location-held-out predictions.

    Each inner test location is excluded from weight calculation,
    PCA fitting, scaling and classifier fitting.

    The best alpha is selected using pooled inner OOF F1.
    """

    unique_groups = np.unique(groups_outer_train)

    logo = LeaveOneGroupOut()

    tuning_rows = []

    for alpha in ALPHAS:

        inner_true = []
        inner_pred = []

        valid_inner_folds = 0
        skipped_inner_folds = 0

        for inner_train_idx, inner_test_idx in logo.split(
            X_outer_train,
            y_outer_train,
            groups_outer_train,
        ):

            X_train = X_outer_train[inner_train_idx]
            y_train = y_outer_train[inner_train_idx]

            X_test = X_outer_train[inner_test_idx]
            y_test = y_outer_train[inner_test_idx]

            # Training data must contain both classes.
            if len(np.unique(y_train)) < 2:
                skipped_inner_folds += 1
                continue

            try:
                predictions, _ = fit_predict(
                    X_train,
                    y_train,
                    X_test,
                    components,
                    alpha=alpha,
                )

                inner_true.extend(y_test.tolist())
                inner_pred.extend(predictions.tolist())

                valid_inner_folds += 1

            except Exception:
                skipped_inner_folds += 1

        if len(inner_true) == 0:
            score = np.nan
            balanced = np.nan
        else:
            score = f1_score(
                inner_true,
                inner_pred,
                zero_division=0,
            )

            balanced = balanced_accuracy_score(
                inner_true,
                inner_pred,
            )

        tuning_rows.append({
            "outer_fold": outer_fold,
            "alpha": alpha,
            "variance_percent": alpha * 100,
            "fisher_percent": (1 - alpha) * 100,
            "inner_f1": score,
            "inner_balanced_accuracy": balanced,
            "valid_inner_folds": valid_inner_folds,
            "skipped_inner_folds": skipped_inner_folds,
            "inner_predictions": len(inner_true),
        })

    valid_rows = [
        row for row in tuning_rows
        if np.isfinite(row["inner_f1"])
    ]

    if not valid_rows:
        raise ValueError(
            "No valid inner validation predictions. "
            "Cannot select alpha reliably."
        )

    # Highest inner F1 wins.
    # Ties are resolved in favour of the more balanced weighting.
    best_row = max(
        valid_rows,
        key=lambda row: (
            row["inner_f1"],
            -abs(row["alpha"] - 0.5),
        ),
    )

    return best_row["alpha"], tuning_rows


# ============================================================
# NESTED LOCATION-HELD-OUT EVALUATION
# ============================================================


def run_nested_evaluation(X, y, groups, components):
    """
    Fixed-alpha comparison using identical outer
    Leave-One-Location-Out folds.

    No alpha selection is performed.

    Each alpha is evaluated independently using:
        - Training locations only for wavelength weights
        - Training locations only for PCA
        - Training locations only for classifier fitting

    All methods receive exactly the same outer test samples.
    """

    outer_logo = LeaveOneGroupOut()

    method_names = {
        None: "Ordinary PCA",
        1.00: "Variance 100% / Fisher 0%",
        0.75: "Variance 75% / Fisher 25%",
        0.50: "Variance 50% / Fisher 50%",
        0.25: "Variance 25% / Fisher 75%",
        0.00: "Variance 0% / Fisher 100%",
    }

    outer_predictions = {
        name: np.full(len(y), -1, dtype=int)
        for name in method_names.values()
    }

    fold_rows = []
    selected_rows = []
    tuning_rows = []

    print("\n" + "=" * 75)
    print("FIXED-ALPHA LOCATION-HELD-OUT COMPARISON")
    print("=" * 75)

    n_locations = len(np.unique(groups))

    for outer_fold, (train_idx, test_idx) in enumerate(
        outer_logo.split(X, y, groups),
        start=1,
    ):

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]

        held_location = str(groups[test_idx][0])

        print(f"\nOuter fold {outer_fold}/{n_locations}")
        print(f"Held-out location: {held_location}")
        print(
            f"Train samples: {len(train_idx)} | "
            f"Test samples: {len(test_idx)}"
        )

        if len(np.unique(y_train)) < 2:
            print("WARNING: Training split has one class. Skipping.")
            continue

        # Ordinary PCA baseline and all five fixed-alpha methods.
        strategies = [None] + ALPHAS

        for alpha in strategies:

            method_name = method_names[alpha]

            try:
                predictions, explained_variance = fit_predict(
                    X_train,
                    y_train,
                    X_test,
                    components,
                    alpha=alpha,
                )

                outer_predictions[method_name][test_idx] = predictions

                metrics = calculate_metrics(y_test, predictions)

                fold_rows.append({
                    "outer_fold": outer_fold,
                    "held_out_location": held_location,
                    "method": method_name,
                    "alpha": np.nan if alpha is None else alpha,
                    "variance_percent": (
                        np.nan if alpha is None else alpha * 100
                    ),
                    "fisher_percent": (
                        np.nan if alpha is None else (1 - alpha) * 100
                    ),
                    "explained_variance": explained_variance,
                    "test_samples": len(test_idx),
                    **metrics,
                })

                # Retain this table for a clear record of the
                # fixed strategy evaluated in each outer fold.
                selected_rows.append({
                    "outer_fold": outer_fold,
                    "held_out_location": held_location,
                    "selected_alpha": (
                        np.nan if alpha is None else alpha
                    ),
                    "variance_percent": (
                        np.nan if alpha is None else alpha * 100
                    ),
                    "fisher_percent": (
                        np.nan if alpha is None else (1 - alpha) * 100
                    ),
                    "method": method_name,
                    "train_samples": len(train_idx),
                    "test_samples": len(test_idx),
                })

                print(
                    f"  {method_name}: F1={metrics['f1']:.4f}"
                )

            except Exception as exc:
                print(f"  {method_name} failed: {exc}")

    return (
        outer_predictions,
        fold_rows,
        selected_rows,
        tuning_rows,
    )


# ============================================================
# SUMMARY / OUTPUT
# ============================================================


def save_outputs(
    y,
    outer_predictions,
    fold_rows,
    selected_rows,
    tuning_rows,
    loading_errors,
    dataset_info,
):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_df = pd.DataFrame(fold_rows)
    selected_df = pd.DataFrame(selected_rows)
    tuning_df = pd.DataFrame(tuning_rows)
    errors_df = pd.DataFrame(loading_errors)

    summary_rows = []

    for method, predictions in outer_predictions.items():

        valid = predictions >= 0

        if not np.any(valid):
            continue

        metrics = calculate_metrics(
            y[valid],
            predictions[valid],
        )

        summary_rows.append({
            "method": method,
            "evaluated_samples": int(np.sum(valid)),
            **metrics,
        })

    summary_df = pd.DataFrame(summary_rows)

    # Save all CSV files.
    summary_df.to_csv(
        OUTPUT_DIR / "fixed_alpha_summary.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT_DIR / "fixed_alpha_outer_fold_results.csv",
        index=False,
    )

    selected_df.to_csv(
        OUTPUT_DIR / "fixed_alpha_per_fold.csv",
        index=False,
    )

    tuning_df.to_csv(
        OUTPUT_DIR / "inner_tuning_not_used.csv",
        index=False,
    )

    errors_df.to_csv(
        OUTPUT_DIR / "fixed_alpha_loading_errors.csv",
        index=False,
    )

    # ========================================================
    # TERMINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("FIXED-ALPHA COMPARISON RESULTS")
    print("=" * 75)

    print("\nDATASET")
    print("-" * 75)

    for key, value in dataset_info.items():
        print(f"{key}: {value}")

    print("\nFIXED-ALPHA VALIDATION SUMMARY")
    print("-" * 75)

    if summary_df.empty:

        print("No complete outer predictions were produced.")

    else:

        display_cols = [
            "method",
            "evaluated_samples",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "TN",
            "FP",
            "FN",
            "TP",
        ]

        print(
            summary_df[display_cols].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    # ========================================================
    # BEST FIXED-ALPHA STRATEGY
    # ========================================================

    print("\nBEST FIXED-ALPHA STRATEGY")
    print("-" * 75)

    if not summary_df.empty:

        ordinary = summary_df[
            summary_df["method"] == "Ordinary PCA"
        ]

        fixed_methods = summary_df[
            summary_df["method"] != "Ordinary PCA"
        ]

        if not ordinary.empty and not fixed_methods.empty:

            ordinary_f1 = ordinary.iloc[0]["f1"]

            best_fixed = fixed_methods.sort_values(
                "f1",
                ascending=False,
            ).iloc[0]

            delta = best_fixed["f1"] - ordinary_f1

            print(f"Best strategy: {best_fixed['method']}")
            print(f"Ordinary PCA F1: {ordinary_f1:.4f}")
            print(f"Best fixed-alpha F1: {best_fixed['f1']:.4f}")

            print(
                f"F1 difference: {delta:+.4f} "
                f"({delta * 100:+.2f} percentage points)"
            )

        else:
            print("Could not compare Ordinary and weighted PCA.")

    else:
        print("No results available.")

    # ========================================================
    # FOLD RESULTS
    # ========================================================

    print("\nFOLD RESULTS")
    print("-" * 75)

    if fold_df.empty:
        print("No fold results available.")
    else:
        print(
            fold_df[
                [
                    "held_out_location",
                    "method",
                    "test_samples",
                    "f1",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    # ========================================================
    # LOADING ERRORS
    # ========================================================

    print("\nLOADING ERRORS")
    print("-" * 75)

    print(f"Files with loading/matching errors: {len(errors_df)}")

    if not errors_df.empty:
        print(errors_df.head(10).to_string(index=False))

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    print("\nOUTPUT FILES")
    print("-" * 75)

    for filename in [
        "fixed_alpha_summary.csv",
        "fixed_alpha_outer_fold_results.csv",
        "fixed_alpha_per_fold.csv",
        "inner_tuning_not_used.csv",
        "fixed_alpha_loading_errors.csv",
    ]:
        print(OUTPUT_DIR / filename)

    print("\n" + "=" * 75)
    print("FIXED-ALPHA EXPERIMENT COMPLETED")
    print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Nested-CV optimization of Mineral-Aware PCA weights"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
        help="Root directory containing L, TA and SC folders",
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=str(DEFAULT_METADATA),
        help="Metadata Excel workbook",
    )

    parser.add_argument(
        "--components",
        type=int,
        default=10,
        help="Number of PCA components",
    )

    args = parser.parse_args()

    if args.components < 1:
        parser.error("--components must be at least 1")

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )

    print("=" * 75)
    print("MINERAL-AWARE PCA WEIGHT OPTIMIZATION")
    print("=" * 75)

    print(f"Data directory: {args.data}")
    print(f"Metadata: {args.metadata}")
    print(f"PCA components: {args.components}")
    print(f"Alpha values: {ALPHAS}")

    print("\nLoading metadata...")

    try:
        metadata_records = load_metadata(args.metadata)

        print(
            f"Metadata rows with location information: "
            f"{len(metadata_records)}"
        )

        print("\nLoading spectra...")

        (
            X,
            y,
            groups,
            instruments,
            filenames,
            class_counts,
            instrument_counts,
            errors,
        ) = load_dataset(
            args.data,
            metadata_records,
        )

    except Exception as exc:
        print(f"\nFATAL ERROR: {exc}")
        sys.exit(1)

    print("\n" + "=" * 75)
    print("DATASET LOADING SUMMARY")
    print("=" * 75)

    print(f"Usable L/TA samples: {len(X)}")
    print(f"Confirmed lithium L: {np.sum(y == 1)}")
    print(f"Training-area TA: {np.sum(y == 0)}")
    print(f"Unique locations: {len(np.unique(groups))}")
    print(f"Spectral bands: {X.shape[1]}")

    print("\nClass counts including SC:")
    for key, value in class_counts.items():
        print(f"  {key}: {value}")

    print("\nInstrument counts:")
    for key, value in instrument_counts.items():
        print(f"  {key}: {value}")

    print(f"\nLoading/matching errors: {len(errors)}")

    if errors:
        print("First 10 loading errors:")
        for error in errors[:10]:
            print(
                f"  {Path(error['file']).name}: {error['error']}"
            )

    if len(np.unique(groups)) < 3:
        print(
            "\nFATAL ERROR: At least 3 distinct locations are "
            "needed for nested location-held-out validation."
        )
        sys.exit(1)

    if len(np.unique(y)) < 2:
        print("\nFATAL ERROR: Both L and TA classes are required.")
        sys.exit(1)

    dataset_info = {
        "Usable L/TA samples": len(X),
        "L samples": int(np.sum(y == 1)),
        "TA samples": int(np.sum(y == 0)),
        "SC spectra discovered": class_counts["SC"],
        "Unique locations": len(np.unique(groups)),
        "Wavelength bands": X.shape[1],
        "Wavelength range": (
            f"{WAVELENGTH_MIN}-{WAVELENGTH_MAX} nm"
        ),
        "ASD spectra loaded": instrument_counts["ASD"],
        "SR-6500 spectra loaded": instrument_counts["SR-6500"],
        "Loading/matching errors": len(errors),
    }

    print("\nStarting nested validation...")

    (
        outer_predictions,
        fold_rows,
        selected_rows,
        tuning_rows,
    ) = run_nested_evaluation(
        X,
        y,
        groups,
        args.components,
    )

    save_outputs(
        y,
        outer_predictions,
        fold_rows,
        selected_rows,
        tuning_rows,
        errors,
        dataset_info,
    )


if __name__ == "__main__":
    main()
