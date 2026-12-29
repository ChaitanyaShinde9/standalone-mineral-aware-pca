
"""
INSTRUMENT-SPECIFIC MINERAL-AWARE PCA COMPARISON

Experiments:
1. Combined ASD + SR-6500
2. ASD only
3. SR-6500 only

Methods:
- Ordinary PCA
- Mineral-Aware PCA

Evaluation:
- Location-held-out Leave-One-Group-Out cross-validation
- Binary task: confirmed lithium references (L) vs training-area pegmatite (TA)
- SC spectra are excluded from training and evaluation in this experiment.
- Wavelength weights are learned using training-fold data only.

This is a separate experiment. It does not modify mineral_aware_pca_v3.py.
"""

from pathlib import Path
import argparse
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "lithium_spectra"
    / "Database"
    / "Lab spectra"
    / "Raw spectra"
)

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "instrument_specific_pca"

DEFAULT_COMPONENTS = 10

# Same broad weighting strategy used in the V3 approach:
# 20% spectral variance + 80% supervised Fisher score.
VARIANCE_ALPHA = 0.20
FISHER_BETA = 0.80

WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0

RANDOM_STATE = 42


# ============================================================
# FILE AND METADATA HELPERS
# ============================================================

def normalize_text(value):
    """Normalize filenames and metadata strings for matching."""
    if value is None:
        return ""

    text = str(value).strip().lower()

    # Remove common file extensions repeatedly.
    changed = True
    while changed:
        changed = False
        for extension in (".txt", ".sr", ".asd", ".csv"):
            if text.endswith(extension):
                text = text[:-len(extension)]
                changed = True

    return re.sub(r"[^a-z0-9]", "", text)


def filename_variants(path):
    """Return filename variants to improve workbook matching."""
    name = path.name
    variants = set()

    variants.add(normalize_text(name))

    current = name
    for _ in range(4):
        suffix = Path(current).suffix
        if not suffix:
            break
        current = current[:-len(suffix)]
        variants.add(normalize_text(current))

    return {v for v in variants if v}


def find_metadata_file(user_path=None):
    if user_path:
        path = Path(user_path)
        if not path.exists():
            raise FileNotFoundError(f"Metadata workbook not found: {path}")
        return path

    candidates = [
        PROJECT_ROOT / "data" / "Spectra_list_complete_fixed.xlsx",
        PROJECT_ROOT / "data" / "Spectra_list_lab.xlsx",
        PROJECT_ROOT / "Spectra_list_complete_fixed.xlsx",
        PROJECT_ROOT / "Spectra_list_lab.xlsx",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not automatically find the metadata workbook.\n"
        "Run the script with --metadata followed by the workbook path."
    )


def find_location_column(columns):
    """Identify a likely location/site column."""
    for column in columns:
        name = str(column).strip().lower()

        if (
            "location" in name
            or "locality" in name
            or name == "site"
            or "sampling site" in name
        ):
            return column

    return None


def build_metadata_lookup(workbook_path, spectrum_files):
    """
    Match raw spectrum filenames to workbook rows and retrieve locations.

    Searches all workbook sheets and compares normalized filename variants.
    """
    target_variants = {}

    for path in spectrum_files:
        for variant in filename_variants(path):
            target_variants.setdefault(variant, path.name)

    lookup = {}
    excel = pd.ExcelFile(workbook_path)

    for sheet_name in excel.sheet_names:
        try:
            frame = pd.read_excel(
                workbook_path,
                sheet_name=sheet_name,
                dtype=str
            )
        except Exception:
            continue

        if frame.empty:
            continue

        location_column = find_location_column(frame.columns)

        if location_column is None:
            continue

        for _, row in frame.iterrows():
            location = row.get(location_column)

            if pd.isna(location):
                continue

            location = str(location).strip()

            if not location or location.lower() in {
                "nan", "none", "unknown", "na", "n/a"
            }:
                continue

            for value in row.tolist():
                if value is None or pd.isna(value):
                    continue

                key = normalize_text(value)

                if key in target_variants:
                    filename = target_variants[key]
                    lookup[filename] = location

    return lookup


# ============================================================
# SPECTRAL FILE LOADING
# ============================================================

def read_spectrum(file_path):
    """
    Read ASD or SR-6500 text spectrum.

    ASD reflectance is assumed to already be fractional.
    SR-6500 percentage reflectance is divided by 100.
    """
    lines = file_path.read_text(
        encoding="utf-8",
        errors="ignore"
    ).splitlines()

    header_index = None
    instrument = None

    for index, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()

        if re.match(r"^wvl\s+reflect(?:ance)?\.?\s*%", low):
            header_index = index
            instrument = "SR-6500"
            break

        if re.match(
            r"^wavelength\s+(?!range\b)[^\s:]+(?:\s|$)",
            low
        ):
            header_index = index
            instrument = "ASD"
            break

    if header_index is None:
        raise ValueError("Recognized spectral header not found")

    wavelength = []
    reflectance = []

    number_pattern = re.compile(
        r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    )

    for line in lines[header_index + 1:]:
        values = number_pattern.findall(line)

        if len(values) < 2:
            continue

        try:
            wl = float(values[0])
            refl = float(values[1])
        except ValueError:
            continue

        if not (300 <= wl <= 2600):
            continue

        wavelength.append(wl)
        reflectance.append(refl)

    wavelength = np.asarray(wavelength, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelength) < 100:
        raise ValueError(
            f"Too few spectral values found: {len(wavelength)}"
        )

    if instrument == "SR-6500":
        reflectance = reflectance / 100.0

    if not np.all(np.isfinite(reflectance)):
        raise ValueError("Non-finite reflectance values")

    if np.any(reflectance < 0):
        raise ValueError("Negative reflectance values")

    if np.any(reflectance > 1):
        raise ValueError(
            "Reflectance above 1 after instrument normalization"
        )

    if not np.all(np.diff(wavelength) > 0):
        raise ValueError("Wavelengths are not strictly increasing")

    return wavelength, reflectance, instrument


def discover_spectra(data_root):
    records = []

    for category in ("L", "TA", "SC"):
        category_dir = data_root / category

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Expected category folder not found: {category_dir}"
            )

        for path in category_dir.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {".txt", ".sr", ".asd"}:
                continue

            records.append({
                "path": path,
                "category": category,
            })

    return records


def load_dataset(data_root, metadata_path):
    records = discover_spectra(data_root)

    print(f"\nDiscovered raw spectrum files: {len(records)}")

    metadata_lookup = build_metadata_lookup(
        metadata_path,
        [record["path"] for record in records]
    )

    print(
        "Files matched to location metadata: "
        f"{len(metadata_lookup)} / {len(records)}"
    )

    loaded = []
    errors = []

    reference_wavelength = None

    for record in records:
        path = record["path"]
        category = record["category"]

        try:
            wavelength, reflectance, instrument = read_spectrum(path)

            if reference_wavelength is None:
                reference_wavelength = wavelength.copy()

            if (
                len(wavelength) != len(reference_wavelength)
                or not np.allclose(
                    wavelength,
                    reference_wavelength,
                    atol=1e-6
                )
            ):
                raise ValueError("Wavelength grid differs from reference")

            location = metadata_lookup.get(path.name)

            if not location:
                raise ValueError("Location not found in metadata workbook")

            # SNV normalization, performed independently per spectrum.
            mean = np.mean(reflectance)
            std = np.std(reflectance)

            if std <= 1e-12:
                raise ValueError("Zero or near-zero spectrum standard deviation")

            snv = (reflectance - mean) / std

            loaded.append({
                "filename": path.name,
                "category": category,
                "instrument": instrument,
                "location": location,
                "reflectance": snv,
            })

        except Exception as exc:
            errors.append({
                "filename": path.name,
                "category": category,
                "error": str(exc),
            })

    if not loaded:
        raise RuntimeError("No spectra were successfully loaded.")

    print(f"Successfully loaded: {len(loaded)}")
    print(f"Loading errors:      {len(errors)}")

    if errors:
        print("\nFirst loading errors:")
        for item in errors[:10]:
            print(f"  {item['filename']}: {item['error']}")

    return loaded, reference_wavelength, errors


# ============================================================
# MINERAL-AWARE WAVELENGTH WEIGHTS
# ============================================================

def minmax_scale(values):
    values = np.asarray(values, dtype=float)

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum <= 1e-12:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)


def calculate_mineral_weights(X_train, y_train):
    """
    Calculate training-fold-only wavelength weights.

    Fisher score:
        (mean_L - mean_TA)^2 / (variance_L + variance_TA)

    Final score:
        20% normalized variance + 80% normalized Fisher score.

    Scores are mapped to [0.25, 4.0].
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    variance_score = np.var(X_train, axis=0)
    variance_score = minmax_scale(variance_score)

    lithium = X_train[y_train == 1]
    training_area = X_train[y_train == 0]

    if len(lithium) == 0 or len(training_area) == 0:
        raise ValueError(
            "Both L and TA classes are required to calculate weights."
        )

    mean_l = np.mean(lithium, axis=0)
    mean_ta = np.mean(training_area, axis=0)

    var_l = np.var(lithium, axis=0)
    var_ta = np.var(training_area, axis=0)

    fisher_score = (
        (mean_l - mean_ta) ** 2
        / (var_l + var_ta + 1e-10)
    )

    fisher_score = np.nan_to_num(
        fisher_score,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    fisher_score = minmax_scale(fisher_score)

    combined_score = (
        VARIANCE_ALPHA * variance_score
        + FISHER_BETA * fisher_score
    )

    combined_score = minmax_scale(combined_score)

    weights = (
        WEIGHT_MIN
        + combined_score * (WEIGHT_MAX - WEIGHT_MIN)
    )

    return weights


# ============================================================
# PCA + CLASSIFIER
# ============================================================

def fit_predict_pca(
    X_train,
    X_test,
    y_train,
    components,
    mineral_aware=False
):
    """Fit PCA and SVC using training data only."""

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    if mineral_aware:
        weights = calculate_mineral_weights(X_train, y_train)
        sqrt_weights = np.sqrt(weights)

        X_train = X_train * sqrt_weights
        X_test = X_test * sqrt_weights

    max_components = min(
        components,
        X_train.shape[0] - 1,
        X_train.shape[1]
    )

    if max_components < 1:
        raise ValueError("Not enough training samples for PCA.")

    pca = PCA(
        n_components=max_components,
        svd_solver="full"
    )

    train_pca = pca.fit_transform(X_train)
    test_pca = pca.transform(X_test)

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_pca)
    test_scaled = scaler.transform(test_pca)

    classifier = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    )

    classifier.fit(train_scaled, y_train)

    return classifier.predict(test_scaled)


# ============================================================
# LOCATION-HELD-OUT EVALUATION
# ============================================================

def evaluate_experiment(records, experiment_name, components):
    """
    Evaluate ordinary and mineral-aware PCA with identical folds.

    L  = positive class (1)
    TA = negative class (0)
    SC = excluded
    """

    development = [
        row for row in records
        if row["category"] in {"L", "TA"}
    ]

    if not development:
        raise ValueError("No L/TA development spectra available.")

    X = np.vstack([row["reflectance"] for row in development])

    y = np.asarray([
        1 if row["category"] == "L" else 0
        for row in development
    ])

    groups = np.asarray([
        row["location"]
        for row in development
    ])

    filenames = [row["filename"] for row in development]

    class_counts = {
        "L": int(np.sum(y == 1)),
        "TA": int(np.sum(y == 0)),
    }

    unique_groups = np.unique(groups)

    print("\n" + "=" * 72)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 72)
    print(f"Development spectra : {len(y)}")
    print(f"L spectra           : {class_counts['L']}")
    print(f"TA spectra          : {class_counts['TA']}")
    print(f"Unique locations    : {len(unique_groups)}")
    print(f"PCA components      : {components}")

    if len(unique_groups) < 2:
        print("SKIPPED: Fewer than two locations.")
        return []

    logo = LeaveOneGroupOut()

    predictions = {
        "Ordinary PCA": np.full(len(y), -1, dtype=int),
        "Mineral-Aware PCA": np.full(len(y), -1, dtype=int),
    }

    fold_rows = []

    for fold_number, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups),
        start=1
    ):
        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        test_location = groups[test_idx][0]

        # A training fold must contain both classes.
        if len(np.unique(y_train)) < 2:
            print(
                f"  Fold {fold_number}: skipped "
                f"({test_location}) - training fold has one class"
            )
            continue

        for method_name, aware in [
            ("Ordinary PCA", False),
            ("Mineral-Aware PCA", True),
        ]:
            try:
                pred = fit_predict_pca(
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    components=components,
                    mineral_aware=aware
                )

                predictions[method_name][test_idx] = pred

                fold_rows.append({
                    "experiment": experiment_name,
                    "location": test_location,
                    "method": method_name,
                    "samples": len(test_idx),
                    "accuracy": accuracy_score(y_test, pred),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_test, pred
                    ),
                    "precision": precision_score(
                        y_test, pred, zero_division=0
                    ),
                    "recall": recall_score(
                        y_test, pred, zero_division=0
                    ),
                    "f1": f1_score(
                        y_test, pred, zero_division=0
                    ),
                })

            except Exception as exc:
                print(
                    f"  Fold {fold_number}, {method_name}: "
                    f"ERROR - {exc}"
                )

        print(
            f"  Fold {fold_number:02d}/{len(unique_groups)} "
            f"| held-out location: {test_location}"
        )

    summary_rows = []

    print("\nPOOLED LOCATION-HELD-OUT RESULTS")
    print("-" * 72)

    for method_name, pred_all in predictions.items():
        valid = pred_all >= 0

        if not np.any(valid):
            print(f"{method_name}: no valid predictions")
            continue

        y_true = y[valid]
        y_pred = pred_all[valid]

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        result = {
            "experiment": experiment_name,
            "method": method_name,
            "samples_evaluated": int(np.sum(valid)),
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(
                y_true, y_pred
            ),
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

        summary_rows.append(result)

        print(f"\n{method_name}")
        print(f"  Samples evaluated : {result['samples_evaluated']}")
        print(f"  Accuracy          : {result['accuracy']:.4f}")
        print(f"  Balanced accuracy : {result['balanced_accuracy']:.4f}")
        print(f"  Precision          : {result['precision']:.4f}")
        print(f"  Recall             : {result['recall']:.4f}")
        print(f"  F1                 : {result['f1']:.4f}")
        print(f"  Confusion matrix   : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    if len(summary_rows) == 2:
        ordinary = next(
            row for row in summary_rows
            if row["method"] == "Ordinary PCA"
        )
        aware = next(
            row for row in summary_rows
            if row["method"] == "Mineral-Aware PCA"
        )

        difference = aware["f1"] - ordinary["f1"]

        print("\nMINERAL-AWARE PCA F1 CHANGE")
        print(
            f"  {difference:+.4f} "
            f"({difference * 100:+.2f} percentage points)"
        )

    return summary_rows, fold_rows


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare PCA across ASD and SR-6500 instruments."
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA_ROOT),
        help="Raw spectra root containing L, TA and SC folders."
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Path to the Excel metadata workbook."
    )

    parser.add_argument(
        "--components",
        type=int,
        default=DEFAULT_COMPONENTS,
        help="Number of PCA components."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Output directory."
    )

    args = parser.parse_args()

    data_root = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(
            f"Raw spectra directory not found: {data_root}"
        )

    if args.components < 1:
        raise ValueError("--components must be at least 1.")

    metadata_path = find_metadata_file(args.metadata)

    print("=" * 72)
    print("INSTRUMENT-SPECIFIC MINERAL-AWARE PCA COMPARISON")
    print("=" * 72)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Data root    : {data_root}")
    print(f"Metadata     : {metadata_path}")
    print(f"Output       : {output_dir}")
    print(f"Components   : {args.components}")

    loaded, wavelengths, errors = load_dataset(
        data_root,
        metadata_path
    )

    # Print actual instrument/category counts.
    count_frame = pd.DataFrame([
        {
            "category": row["category"],
            "instrument": row["instrument"],
        }
        for row in loaded
    ])

    print("\nLOADED CATEGORY / INSTRUMENT COUNTS")
    print("-" * 72)
    print(
        pd.crosstab(
            count_frame["category"],
            count_frame["instrument"],
            margins=True
        ).to_string()
    )

    # SC is retained in the loaded dataset but not used for the
    # L-versus-TA location-held-out PCA comparison.
    experiments = [
        (
            "Combined ASD + SR-6500",
            loaded
        ),
        (
            "ASD only",
            [
                row for row in loaded
                if row["instrument"] == "ASD"
            ]
        ),
        (
            "SR-6500 only",
            [
                row for row in loaded
                if row["instrument"] == "SR-6500"
            ]
        ),
    ]

    all_summary_rows = []
    all_fold_rows = []

    for experiment_name, experiment_records in experiments:
        if not experiment_records:
            print(f"\nSkipping {experiment_name}: no spectra.")
            continue

        result = evaluate_experiment(
            records=experiment_records,
            experiment_name=experiment_name,
            components=args.components
        )

        if result:
            summary_rows, fold_rows = result
            all_summary_rows.extend(summary_rows)
            all_fold_rows.extend(fold_rows)

    # Save results.
    summary_path = output_dir / "instrument_pca_summary.csv"
    folds_path = output_dir / "instrument_pca_fold_results.csv"
    errors_path = output_dir / "instrument_pca_loading_errors.csv"

    pd.DataFrame(all_summary_rows).to_csv(
        summary_path,
        index=False
    )

    pd.DataFrame(all_fold_rows).to_csv(
        folds_path,
        index=False
    )

    pd.DataFrame(errors).to_csv(
        errors_path,
        index=False
    )

    # Final terminal summary.
    print("\n" + "=" * 72)
    print("FINAL EXPERIMENT SUMMARY")
    print("=" * 72)

    print(f"Spectra successfully loaded : {len(loaded)}")
    print(f"Loading errors              : {len(errors)}")
    print(f"ASD spectra                 : {sum(r['instrument'] == 'ASD' for r in loaded)}")
    print(f"SR-6500 spectra             : {sum(r['instrument'] == 'SR-6500' for r in loaded)}")
    print(f"Wavelength bands            : {len(wavelengths)}")
    print(f"Wavelength range            : {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
    print(f"PCA components              : {args.components}")

    if all_summary_rows:
        summary_frame = pd.DataFrame(all_summary_rows)

        print("\nCOMPARISON TABLE")
        print("-" * 72)

        columns = [
            "experiment",
            "method",
            "samples_evaluated",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
        ]

        print(
            summary_frame[columns].to_string(
                index=False,
                formatters={
                    "accuracy": "{:.4f}".format,
                    "balanced_accuracy": "{:.4f}".format,
                    "precision": "{:.4f}".format,
                    "recall": "{:.4f}".format,
                    "f1": "{:.4f}".format,
                }
            )
        )
    else:
        print("\nWARNING: No valid experiment results were produced.")

    print("\nOUTPUT FILES")
    print("-" * 72)
    print(summary_path)
    print(folds_path)
    print(errors_path)

    print("\nIMPORTANT INTERPRETATION")
    print(
        "ASD-only and SR-6500-only results are diagnostic. "
        "Their sample populations differ."
    )
    print(
        "SC spectra were not used in this L-versus-TA evaluation."
    )
    print(
        "TA is a training-area pegmatite reference category, "
        "not a guaranteed lithium-free class."
    )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
