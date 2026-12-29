
from pathlib import Path
import argparse
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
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

REGIONS = {
    # Existing baseline regions
    "Full_350_2500": [(350, 2500)],
    "Visible_350_700": [(350, 699)],
    "NIR_700_1300": [(700, 1299)],
    "SWIR_1300_2500": [(1300, 2500)],
    "Combined_Visible_SWIR": [(350, 437), (1800, 2000)],

    # New NIR sub-region experiments
    "NIR_700_900": [(700, 899)],
    "NIR_900_1100": [(900, 1099)],
    "NIR_1100_1300": [(1100, 1299)],
    "NIR_700_1000": [(700, 1000)],
    "NIR_1000_1300": [(1001, 1299)],
}


VARIANCE_ALPHA = 0.75
FISHER_ALPHA = 0.25

MIN_WEIGHT = 0.25
MAX_WEIGHT = 4.0

DEFAULT_DATA = Path("data/lithium_spectra/Database")
DEFAULT_OUTPUT = Path("outputs/wavelength_region_ablation")


# ============================================================
# FILENAME NORMALIZATION
# ============================================================

def normalize_name(name):
    """
    Match spectrum filenames with metadata names.
    Examples:
        sample.sr.txt -> sample
        sample.asd.txt -> sample
        sample.sr -> sample
    """
    name = Path(str(name)).name.lower().strip()

    if name.endswith(".txt"):
        name = name[:-4]

    for suffix in (".asd", ".sr"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    return re.sub(r"[^a-z0-9]", "", name)


# ============================================================
# METADATA
# ============================================================

def load_metadata(path):
    print("\nLoading metadata...")

    sheets = pd.read_excel(path, sheet_name=None)

    frames = []

    for sheet_name, frame in sheets.items():
        if frame is None or frame.empty:
            continue

        frame = frame.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        frames.append(frame)

    if not frames:
        raise ValueError("No usable metadata sheets found.")

    metadata = pd.concat(frames, ignore_index=True)

    # Find spectrum-name column.
    name_col = None

    for col in metadata.columns:
        normalized = re.sub(r"[^a-z]", "", col.lower())

        if normalized in (
            "spectrumname",
            "spectraname",
            "filename",
            "spectrumfilename",
            "spectrafilename",
        ):
            name_col = col
            break

    if name_col is None:
        for col in metadata.columns:
            normalized = re.sub(r"[^a-z]", "", col.lower())
            if "spectrum" in normalized and "name" in normalized:
                name_col = col
                break

    if name_col is None:
        raise ValueError(
            "Could not identify spectrum-name column. "
            f"Available columns: {list(metadata.columns)}"
        )

    # Find location column.
    location_col = None

    for col in metadata.columns:
        normalized = re.sub(r"[^a-z]", "", col.lower())

        if normalized in ("location", "locality", "site"):
            location_col = col
            break

    if location_col is None:
        raise ValueError(
            "Could not identify location column. "
            f"Available columns: {list(metadata.columns)}"
        )

    metadata["_key"] = metadata[name_col].apply(normalize_name)
    metadata["_location"] = metadata[location_col].astype(str).str.strip()

    metadata = metadata[
        (metadata["_key"] != "") &
        (metadata["_location"].notna()) &
        (metadata["_location"] != "") &
        (metadata["_location"].str.lower() != "nan")
    ].copy()

    # Remove ambiguous duplicate keys.
    location_counts = metadata.groupby("_key")["_location"].nunique()
    ambiguous = set(location_counts[location_counts > 1].index)

    if ambiguous:
        print(f"WARNING: Removing {len(ambiguous)} ambiguous metadata keys.")

    metadata = metadata[~metadata["_key"].isin(ambiguous)]
    metadata = metadata.drop_duplicates("_key", keep="first")

    lookup = metadata.set_index("_key")["_location"].to_dict()

    print(f"Metadata records loaded: {len(metadata)}")
    print(f"Spectrum-name column: {name_col}")
    print(f"Location column: {location_col}")

    return lookup


# ============================================================
# SPECTRUM PARSER
# ============================================================

def read_spectrum(path):
    """
    Read ASD or SR-6500 spectrum.

    SR-6500 reflectance is stored as percent and divided by 100.
    ASD reflectance is already fractional and is not divided.
    """

    text = path.read_text(errors="ignore")
    lines = text.splitlines()

    header_index = None
    instrument = None
    conversion = None

    for i, line in enumerate(lines):
        low = line.strip().lower()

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
        raise ValueError("Could not identify spectrum data header.")

    wavelengths = []
    reflectance = []

    for line in lines[header_index + 1:]:
        values = re.findall(
            r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?",
            line
        )

        if len(values) < 2:
            continue

        try:
            wavelength = float(values[0])
            value = float(values[1])
        except ValueError:
            continue

        if 300 <= wavelength <= 2600:
            wavelengths.append(wavelength)
            reflectance.append(value)

    if len(wavelengths) < 100:
        raise ValueError(
            f"Insufficient numeric spectrum data: {len(wavelengths)} points."
        )

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    wavelengths, unique_indices = np.unique(
        wavelengths,
        return_index=True
    )
    reflectance = reflectance[unique_indices]

    if conversion == "percent_to_fraction":
        reflectance = reflectance / 100.0

    # Retain common 350–2500 nm interval.
    valid = (
        (wavelengths >= 350) &
        (wavelengths <= 2500) &
        np.isfinite(reflectance)
    )

    wavelengths = wavelengths[valid]
    reflectance = reflectance[valid]

    if len(wavelengths) < 100:
        raise ValueError("Insufficient data inside 350–2500 nm.")

    # Interpolate to common 1 nm wavelength grid.
    common_wavelengths = np.arange(350, 2501, 1, dtype=float)

    reflectance = np.interp(
        common_wavelengths,
        wavelengths,
        reflectance
    )

    if not np.all(np.isfinite(reflectance)):
        raise ValueError("Non-finite reflectance values.")

    return common_wavelengths, reflectance, instrument


# ============================================================
# SNV
# ============================================================

def apply_snv(X):
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)

    std[std < 1e-12] = 1.0

    return (X - mean) / std


# ============================================================
# DATASET LOADING
# ============================================================

def find_raw_directory(database, category):
    candidates = list(database.rglob(category))

    candidates = [
        p for p in candidates
        if p.is_dir()
        and "continuum removed" not in str(p).lower()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Could not find raw directory for category {category}"
        )

    # Prefer Lab spectra / Raw spectra.
    candidates.sort(
        key=lambda p: (
            "raw spectra" not in str(p).lower(),
            "lab spectra" not in str(p).lower(),
            len(str(p)),
        )
    )

    return candidates[0]


def load_dataset(database, metadata_lookup):
    print("\nLoading raw spectra...")

    records = []
    errors = []

    for category in ("L", "TA", "SC"):
        folder = find_raw_directory(database, category)
        files = sorted(folder.rglob("*"))

        files = [
            p for p in files
            if p.is_file()
            and p.suffix.lower() in (".txt", ".sr", ".asd")
        ]

        print(f"\n{category}: {len(files)} files")
        print(f"Folder: {folder}")

        for path in files:
            try:
                key = normalize_name(path.name)

                location = metadata_lookup.get(key)

                if not location:
                    raise ValueError("Missing location")

                wavelength, reflectance, instrument = read_spectrum(path)

                records.append({
                    "filename": path.name,
                    "category": category,
                    "label": 1 if category == "L" else 0,
                    "location": location,
                    "instrument": instrument,
                    "wavelength": wavelength,
                    "reflectance": reflectance,
                })

            except Exception as exc:
                errors.append({
                    "filename": path.name,
                    "category": category,
                    "error": str(exc),
                })

    # SC is deliberately excluded from binary development evaluation.
    development = [
        r for r in records if r["category"] in ("L", "TA")
    ]

    if not development:
        raise ValueError("No usable L/TA spectra loaded.")

    wavelength_grid = development[0]["wavelength"]

    # Keep raw reflectance here.
    # SNV will be calculated separately for each selected region.
    X = np.vstack([r["reflectance"] for r in development])

    y = np.asarray([r["label"] for r in development], dtype=int)
    groups = np.asarray([r["location"] for r in development])

    filenames = [r["filename"] for r in development]
    categories = [r["category"] for r in development]
    instruments = [r["instrument"] for r in development]

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"Usable L/TA spectra: {len(development)}")
    print(f"L spectra: {int(np.sum(y == 1))}")
    print(f"TA spectra: {int(np.sum(y == 0))}")
    print(f"SC spectra discovered: {sum(r['category'] == 'SC' for r in records)}")
    print(f"Locations: {len(np.unique(groups))}")
    print(f"Wavelength bands: {len(wavelength_grid)}")
    print(f"ASD spectra: {instruments.count('ASD')}")
    print(f"SR-6500 spectra: {instruments.count('SR-6500')}")
    print(f"Loading/matching errors: {len(errors)}")

    if errors:
        print("\nFirst loading errors:")
        for error in errors[:10]:
            print(
                f"  {error['filename']}: "
                f"{error['error']}"
            )

    return (
        wavelength_grid,
        X,
        y,
        groups,
        filenames,
        categories,
        instruments,
        errors,
    )


# ============================================================
# WAVELENGTH MASKS
# ============================================================

def get_region_mask(wavelengths, intervals):
    mask = np.zeros(len(wavelengths), dtype=bool)

    for low, high in intervals:
        mask |= (
            (wavelengths >= low) &
            (wavelengths <= high)
        )

    return mask


# ============================================================
# MINERAL-AWARE WEIGHTS
# ============================================================

def minmax_normalize(values):
    values = np.asarray(values, dtype=float)

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum < 1e-12:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)


def calculate_mineral_weights(X_train, y_train):
    """
    Calculate weights using training data only.

    75% normalized variance + 25% normalized Fisher score.
    """

    variance = np.var(X_train, axis=0)

    X_lithium = X_train[y_train == 1]
    X_ta = X_train[y_train == 0]

    if len(X_lithium) == 0 or len(X_ta) == 0:
        raise ValueError("Training fold contains only one class.")

    mean_lithium = np.mean(X_lithium, axis=0)
    mean_ta = np.mean(X_ta, axis=0)

    var_lithium = np.var(X_lithium, axis=0)
    var_ta = np.var(X_ta, axis=0)

    fisher = (
        (mean_lithium - mean_ta) ** 2
        / (var_lithium + var_ta + 1e-12)
    )

    variance_norm = minmax_normalize(variance)
    fisher_norm = minmax_normalize(fisher)

    combined = (
        VARIANCE_ALPHA * variance_norm
        + FISHER_ALPHA * fisher_norm
    )

    combined_norm = minmax_normalize(combined)

    weights = (
        MIN_WEIGHT
        + (MAX_WEIGHT - MIN_WEIGHT) * combined_norm
    )

    # Preserve mean weight = 1, as in the previous experiments.
    weights = weights / np.mean(weights)

    return weights


# ============================================================
# MODEL FITTING
# ============================================================

def fit_predict_pca(
    X_train,
    X_test,
    y_train,
    components,
    mineral_aware=False
):
    if mineral_aware:
        weights = calculate_mineral_weights(X_train, y_train)

        X_train_used = X_train * np.sqrt(weights)
        X_test_used = X_test * np.sqrt(weights)

    else:
        X_train_used = X_train
        X_test_used = X_test

    n_components = min(
        components,
        X_train_used.shape[0] - 1,
        X_train_used.shape[1],
    )

    if n_components < 1:
        raise ValueError("Not enough samples or bands for PCA.")

    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_pca = pca.fit_transform(X_train_used)
    test_pca = pca.transform(X_test_used)

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_pca)
    test_scaled = scaler.transform(test_pca)

    model = SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight="balanced",
    )

    model.fit(train_scaled, y_train)

    return model.predict(test_scaled)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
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


# ============================================================
# REGION ABLATION
# ============================================================

def run_experiment(
    wavelengths,
    X,
    y,
    groups,
    filenames,
    categories,
    instruments,
    components,
    output_dir,
):
    logo = LeaveOneGroupOut()

    summary_rows = []
    fold_rows = []
    prediction_rows = []

    print("\n" + "=" * 70)
    print("WAVELENGTH REGION ABLATION")
    print("=" * 70)

    for region_name, intervals in REGIONS.items():

        mask = get_region_mask(wavelengths, intervals)
        selected_bands = int(np.sum(mask))

        if selected_bands < 2:
            print(f"Skipping {region_name}: insufficient bands.")
            continue

        # Select wavelengths first, then apply SNV only
        # within the selected wavelength region.
        X_region = X[:, mask]
        X_region = apply_snv(X_region)

        print("\n" + "-" * 70)
        print(f"REGION: {region_name}")
        print(f"Selected wavelength bands: {selected_bands}")
        print("-" * 70)

        predictions = {
            "Ordinary_PCA": np.full(len(y), -1, dtype=int),
            "Mineral_Aware_PCA": np.full(len(y), -1, dtype=int),
        }

        for fold, (train_idx, test_idx) in enumerate(
            logo.split(X_region, y, groups),
            start=1
        ):
            X_train = X_region[train_idx]
            X_test = X_region[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

            location = str(groups[test_idx[0]])

            if len(np.unique(y_train)) < 2:
                print(
                    f"Fold {fold}: skipped - training has one class."
                )
                continue

            ordinary_pred = fit_predict_pca(
                X_train,
                X_test,
                y_train,
                components,
                mineral_aware=False,
            )

            aware_pred = fit_predict_pca(
                X_train,
                X_test,
                y_train,
                components,
                mineral_aware=True,
            )

            predictions["Ordinary_PCA"][test_idx] = ordinary_pred
            predictions["Mineral_Aware_PCA"][test_idx] = aware_pred

            for model_name, pred in (
                ("Ordinary_PCA", ordinary_pred),
                ("Mineral_Aware_PCA", aware_pred),
            ):
                metrics = calculate_metrics(y_test, pred)

                fold_rows.append({
                    "region": region_name,
                    "model": model_name,
                    "fold": fold,
                    "held_out_location": location,
                    "train_samples": len(train_idx),
                    "test_samples": len(test_idx),
                    "selected_bands": selected_bands,
                    **metrics,
                })

            for local_i, global_i in enumerate(test_idx):
                prediction_rows.append({
                    "region": region_name,
                    "fold": fold,
                    "location": location,
                    "filename": filenames[global_i],
                    "category": categories[global_i],
                    "instrument": instruments[global_i],
                    "true_label": int(y[global_i]),
                    "ordinary_prediction": int(ordinary_pred[local_i]),
                    "aware_prediction": int(aware_pred[local_i]),
                })

            print(
                f"Fold {fold}/9: {location} | "
                f"train={len(train_idx)} test={len(test_idx)}"
            )

        # Pooled out-of-fold metrics.
        for model_name, pred in predictions.items():

            valid = pred >= 0

            if not np.any(valid):
                continue

            metrics = calculate_metrics(y[valid], pred[valid])

            summary_rows.append({
                "region": region_name,
                "model": model_name,
                "selected_bands": selected_bands,
                "evaluated_samples": int(np.sum(valid)),
                **metrics,
            })

    summary = pd.DataFrame(summary_rows)
    folds = pd.DataFrame(fold_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "region_ablation_summary.csv"
    folds_path = output_dir / "region_ablation_fold_results.csv"
    predictions_path = output_dir / "region_ablation_predictions.csv"

    summary.to_csv(summary_path, index=False)
    folds.to_csv(folds_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    return summary, folds, predictions_df


# ============================================================
# TERMINAL REPORT
# ============================================================

def print_report(summary, folds, errors, output_dir):

    print("\n" + "=" * 75)
    print("FINAL WAVELENGTH ABLATION RESULTS")
    print("=" * 75)

    if summary.empty:
        print("No results were produced.")
        return

    columns = [
        "region",
        "model",
        "selected_bands",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "fp",
        "fn",
    ]

    display = summary[columns].copy()

    for col in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
    ):
        display[col] = display[col].map(
            lambda x: f"{x:.4f}"
        )

    print(display.to_string(index=False))

    print("\n" + "=" * 75)
    print("MINERAL-AWARE PCA MINUS ORDINARY PCA")
    print("=" * 75)

    for region in summary["region"].unique():

        part = summary[summary["region"] == region]

        ordinary = part[
            part["model"] == "Ordinary_PCA"
        ]

        aware = part[
            part["model"] == "Mineral_Aware_PCA"
        ]

        if ordinary.empty or aware.empty:
            continue

        ordinary = ordinary.iloc[0]
        aware = aware.iloc[0]

        print(f"\n{region}")
        print(
            f"  F1: {ordinary['f1']:.4f} -> "
            f"{aware['f1']:.4f} "
            f"(delta {aware['f1'] - ordinary['f1']:+.4f})"
        )
        print(
            f"  Balanced accuracy: "
            f"{ordinary['balanced_accuracy']:.4f} -> "
            f"{aware['balanced_accuracy']:.4f}"
        )
        print(
            f"  False positives: "
            f"{ordinary['fp']} -> {aware['fp']}"
        )
        print(
            f"  False negatives: "
            f"{ordinary['fn']} -> {aware['fn']}"
        )

    print("\n" + "=" * 75)
    print("FOLD-LEVEL F1 RESULTS")
    print("=" * 75)

    if not folds.empty:
        fold_table = folds.pivot_table(
            index=["region", "held_out_location"],
            columns="model",
            values="f1",
        )

        print(fold_table.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)

    for name in (
        "region_ablation_summary.csv",
        "region_ablation_fold_results.csv",
        "region_ablation_predictions.csv",
    ):
        print(output_dir / name)

    print(f"\nLoading/matching errors: {len(errors)}")

    if errors:
        print("Review errors before treating the results as final.")

    print("\nWAVELENGTH REGION ABLATION COMPLETED")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--components",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    print("=" * 75)
    print("WAVELENGTH REGION ABLATION EXPERIMENT")
    print("=" * 75)

    print(f"Data: {args.data.resolve()}")
    print(f"Metadata: {args.metadata}")
    print(f"Output: {args.output.resolve()}")
    print(f"PCA components: {args.components}")
    print(f"Variance contribution: {VARIANCE_ALPHA:.0%}")
    print(f"Fisher contribution: {FISHER_ALPHA:.0%}")

    metadata_lookup = load_metadata(args.metadata)

    (
        wavelengths,
        X,
        y,
        groups,
        filenames,
        categories,
        instruments,
        errors,
    ) = load_dataset(args.data, metadata_lookup)

    summary, folds, predictions = run_experiment(
        wavelengths=wavelengths,
        X=X,
        y=y,
        groups=groups,
        filenames=filenames,
        categories=categories,
        instruments=instruments,
        components=args.components,
        output_dir=args.output,
    )

    print_report(
        summary,
        folds,
        errors,
        args.output,
    )


if __name__ == "__main__":
    main()
