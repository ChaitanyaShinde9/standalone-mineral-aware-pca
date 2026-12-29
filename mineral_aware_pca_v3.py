
"""
MINERAL-AWARE PCA V3
====================
Full 340-spectrum laboratory dataset.
SR-6500: percentage reflectance / 100.
ASD: fractional reflectance unchanged.
L  = lithium reference class (positive).
TA = training-area reference class (not necessarily lithium-free).
SC = independent spectral-confuser challenge.

Run:
    python mineral_aware_pca_v3.py

Install:
    pip install numpy pandas scikit-learn matplotlib joblib openpyxl
"""

from pathlib import Path
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "lithium_spectra" / "Database"
RAW = DB / "Lab spectra" / "Raw spectra"
WORKBOOK = DB / "Spectra_list_complete_fixed.xlsx"

OUT = ROOT / "outputs" / "mineral_aware_pca_v3"
OUT.mkdir(parents=True, exist_ok=True)

N_COMPONENTS = 10
RANDOM_STATE = 42

VARIANCE_SHARE = 0.20
FISHER_SHARE = 0.80
MIN_WEIGHT = 0.25
MAX_WEIGHT = 4.0

CATEGORIES = ["L", "TA", "SC"]


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_name(value):
    if pd.isna(value):
        return ""

    name = Path(str(value).replace("\\", "/")).name.lower()

    if name.endswith(".txt"):
        name = name[:-4]

    for suffix in (".asd", ".sr"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    return re.sub(r"[^a-z0-9]", "", name)


def get_columns(df):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    def find(options):
        for option in options:
            if option in lookup:
                return lookup[option]
        return None

    return (
        find(["spectrum name", "spectrum", "filename", "file name"]),
        find(["location", "site", "locality"]),
    )






def read_spectrum(file_path):
    """
    Read ASD and SR-6500 spectra.

    ASD:
        Wavelength <sample_name>
        Reflectance is already fractional.

    SR-6500:
        Wvl Reflect. %
        Reflectance is converted from percentage to fraction.
    """
    import re
    import numpy as np

    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.readlines()

    header_index = None
    instrument = None
    conversion = "none"

    for i, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()

        # SR-6500: actual measurement header
        if re.match(r"^wvl\s+reflect(?:ance)?\.?\s*%", low):
            header_index = i
            instrument = "SR-6500"
            conversion = "percent_to_fraction"
            break

        # ASD: wavelength followed by sample name.
        # Explicitly exclude metadata such as "Wavelength Range".
        if re.match(
            r"^wavelength\s+(?!range\b)[^\s:]+(?:\s|$)",
            low
        ):
            header_index = i
            instrument = "ASD"
            conversion = "none"
            break

    if header_index is None:
        raise ValueError(
            f"Actual spectral column header not found: {file_path}"
        )

    wavelengths = []
    reflectance = []

    for line in lines[header_index + 1:]:
        parts = line.strip().replace(",", " ").split()

        if len(parts) < 2:
            continue

        try:
            wl = float(parts[0])
            value = float(parts[1])
        except ValueError:
            continue

        wavelengths.append(wl)
        reflectance.append(value)

    wavelength = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelength) == 0:
        raise ValueError("No numerical spectral measurements found")

    if len(wavelength) != len(reflectance):
        raise ValueError("Wavelength and reflectance lengths differ")

    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Non-finite wavelength values found")

    if not np.all(np.isfinite(reflectance)):
        raise ValueError("Non-finite reflectance values found")

    # Convert only SR-6500 percentage reflectance.
    if instrument == "SR-6500":
        reflectance = reflectance / 100.0

    return wavelength, reflectance, instrument, conversion






def apply_snv(x):
    sd = np.std(x)

    if sd < 1e-12:
        raise ValueError("Near-zero spectral standard deviation")

    return (x - np.mean(x)) / sd


def normalize_score(values):
    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    low = values.min()
    high = values.max()

    if high - low < 1e-12:
        return np.zeros_like(values)

    return (values - low) / (high - low)


# ============================================================
# MINERAL-AWARE WAVELENGTH WEIGHTS
# ============================================================

def calculate_weights(X, y):

    # Variance importance
    variance = np.var(X, axis=0)
    variance_score = normalize_score(variance)

    # Binary Fisher discrimination
    negative = X[y == 0]
    positive = X[y == 1]

    if len(negative) < 2 or len(positive) < 2:
        raise ValueError("Insufficient samples for Fisher score")

    mean0 = np.mean(negative, axis=0)
    mean1 = np.mean(positive, axis=0)

    var0 = np.var(negative, axis=0)
    var1 = np.var(positive, axis=0)

    fisher = (mean1 - mean0) ** 2 / (
        var0 + var1 + 1e-10
    )

    fisher_score = normalize_score(fisher)

    combined = (
        VARIANCE_SHARE * variance_score
        + FISHER_SHARE * fisher_score
    )

    if combined.max() - combined.min() < 1e-12:
        weights = np.ones_like(combined)
    else:
        weights = MIN_WEIGHT + (
            (combined - combined.min())
            / (combined.max() - combined.min())
        ) * (MAX_WEIGHT - MIN_WEIGHT)

    return weights


# ============================================================
# CLASSIFIER AND METRICS
# ============================================================

def create_classifier():

    return make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=False,
            random_state=RANDOM_STATE,
        )
    )


def get_metrics(y_true, y_pred):

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLOADING DATASET")
    print("-" * 70)

    metadata = pd.read_excel(
        WORKBOOK,
        sheet_name="Lab spectra"
    )

    spectrum_col, location_col = get_columns(metadata)

    if spectrum_col is None or location_col is None:
        raise ValueError(
            "Required Spectrum name or Location column not found"
        )

    metadata = metadata.copy()

    metadata["_key"] = metadata[spectrum_col].map(normalize_name)
    metadata = metadata.drop_duplicates("_key")

    lookup = metadata.set_index("_key").to_dict("index")

    records = []
    errors = []

    for category in CATEGORIES:

        folder = RAW / category

        if not folder.exists():
            errors.append({
                "category": category,
                "filename": "",
                "error": "Directory missing"
            })
            continue

        for path in sorted(folder.iterdir()):

            if not path.is_file():
                continue

            if path.suffix.lower() not in (".txt", ".sr", ".asd"):
                continue

            key = normalize_name(path.name)
            meta = lookup.get(key)

            if meta is None:
                errors.append({
                    "category": category,
                    "filename": path.name,
                    "error": "No exact metadata match"
                })
                continue

            try:
                wavelength, reflectance, instrument, conversion = (
                    read_spectrum(path)
                )

                location = meta.get(location_col)

                if pd.isna(location) or not str(location).strip():
                    raise ValueError("Missing location")

                records.append({
                    "category": category,
                    "filename": path.name,
                    "instrument": instrument,
                    "conversion": conversion,
                    "location": str(location).strip(),
                    "wavelength": wavelength,
                    "snv": apply_snv(reflectance),
                })

            except Exception as exc:

                errors.append({
                    "category": category,
                    "filename": path.name,
                    "error": str(exc)
                })

    pd.DataFrame(errors).to_csv(
        OUT / "v3_loading_errors.csv",
        index=False
    )

    loading_rows = []

    for r in records:
        loading_rows.append({
            "category": r["category"],
            "filename": r["filename"],
            "instrument": r["instrument"],
            "location": r["location"],
            "conversion": r["conversion"],
            "status": "loaded",
            "error": ""
        })

    for r in errors:
        loading_rows.append({
            "category": r["category"],
            "filename": r["filename"],
            "instrument": "",
            "location": "",
            "conversion": "",
            "status": "failed",
            "error": r["error"]
        })

    pd.DataFrame(loading_rows).to_csv(
        OUT / "v3_loading_report.csv",
        index=False
    )

    print(f"Loaded spectra : {len(records)}")
    print(f"Failed spectra : {len(errors)}")

    if records:
        print("\nCATEGORY / INSTRUMENT COUNTS")

        summary = pd.DataFrame([
            {
                "category": r["category"],
                "instrument": r["instrument"]
            }
            for r in records
        ]).value_counts().rename("files").reset_index()

        print(summary.to_string(index=False))

        summary.to_csv(
            OUT / "v3_instrument_by_category.csv",
            index=False
        )

    if errors:
        print("\nFIRST 20 LOADING ERRORS")
        print(pd.DataFrame(errors).head(20).to_string(index=False))

    return records


# ============================================================
# LOCATION-HELD-OUT VALIDATION
# ============================================================

def run_validation(records):

    development = [
        r for r in records
        if r["category"] in ("L", "TA")
    ]

    confusers = [
        r for r in records
        if r["category"] == "SC"
    ]

    X = np.vstack([r["snv"] for r in development])

    y = np.asarray([
        1 if r["category"] == "L" else 0
        for r in development
    ])

    groups = np.asarray([
        r["location"] for r in development
    ])

    print("\nDEVELOPMENT DATA")
    print("-" * 70)
    print(f"Lithium reference spectra : {np.sum(y == 1)}")
    print(f"TA reference spectra      : {np.sum(y == 0)}")
    print(f"Unique locations          : {len(np.unique(groups))}")
    print(f"Independent SC spectra    : {len(confusers)}")

    if len(np.unique(groups)) < 2:
        raise ValueError("Not enough locations for location-held-out CV")

    logo = LeaveOneGroupOut()

    predictions = []
    fold_results = []
    weight_list = []

    print("\nLOCATION-HELD-OUT VALIDATION")
    print("-" * 70)

    for fold, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups),
        start=1
    ):

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        location = groups[test_idx][0]

        if len(np.unique(y_train)) < 2:
            warnings.warn(f"Skipping fold {location}: one training class")
            continue

        components = min(
            N_COMPONENTS,
            len(train_idx) - 1,
            X.shape[1]
        )

        # Ordinary PCA
        ordinary_pca = PCA(
            n_components=components,
            svd_solver="full"
        )

        Z_train = ordinary_pca.fit_transform(X_train)
        Z_test = ordinary_pca.transform(X_test)

        ordinary_model = create_classifier()
        ordinary_model.fit(Z_train, y_train)

        ordinary_pred = ordinary_model.predict(Z_test)

        # Mineral-aware PCA
        weights = calculate_weights(X_train, y_train)
        weight_list.append(weights)

        aware_pca = PCA(
            n_components=components,
            svd_solver="full"
        )

        ZA_train = aware_pca.fit_transform(
            X_train * np.sqrt(weights)
        )

        ZA_test = aware_pca.transform(
            X_test * np.sqrt(weights)
        )

        aware_model = create_classifier()
        aware_model.fit(ZA_train, y_train)

        aware_pred = aware_model.predict(ZA_test)

        ordinary_metrics = get_metrics(y_test, ordinary_pred)
        aware_metrics = get_metrics(y_test, aware_pred)

        fold_results.append({
            "fold": fold,
            "location": location,
            "test_samples": len(test_idx),
            **{
                f"ordinary_{k}": v
                for k, v in ordinary_metrics.items()
            },
            **{
                f"aware_{k}": v
                for k, v in aware_metrics.items()
            }
        })

        for j, index in enumerate(test_idx):

            r = development[index]

            predictions.append({
                "fold": fold,
                "location": location,
                "filename": r["filename"],
                "category": r["category"],
                "instrument": r["instrument"],
                "true_label": int(y[index]),
                "ordinary_prediction": int(ordinary_pred[j]),
                "aware_prediction": int(aware_pred[j])
            })

        print(
            f"Fold {fold:02d} | {str(location)[:25]:25s} | "
            f"n={len(test_idx):3d} | "
            f"Ordinary F1={ordinary_metrics['f1']:.4f} | "
            f"Aware F1={aware_metrics['f1']:.4f}"
        )

    if not predictions:
        raise RuntimeError("No validation predictions produced")

    pred_df = pd.DataFrame(predictions)
    fold_df = pd.DataFrame(fold_results)

    pred_df.to_csv(
        OUT / "v3_location_heldout_predictions.csv",
        index=False
    )

    fold_df.to_csv(
        OUT / "v3_location_heldout_fold_metrics.csv",
        index=False
    )

    y_true = pred_df["true_label"].to_numpy()

    ordinary_pred = pred_df["ordinary_prediction"].to_numpy()
    aware_pred = pred_df["aware_prediction"].to_numpy()

    ordinary_metrics = get_metrics(y_true, ordinary_pred)
    aware_metrics = get_metrics(y_true, aware_pred)

    comparison = pd.DataFrame([
        {"model": "Ordinary PCA", **ordinary_metrics},
        {"model": "Mineral-Aware PCA v3", **aware_metrics}
    ])

    comparison.to_csv(
        OUT / "v3_comparison_metrics.csv",
        index=False
    )

    print("\nPOOLED VALIDATION RESULTS")
    print("-" * 70)
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    difference = aware_metrics["f1"] - ordinary_metrics["f1"]

    print(
        f"\nAware minus Ordinary F1: "
        f"{difference:+.4f} ({difference * 100:+.2f} percentage points)"
    )

    # Mean fold weights are descriptive; each fold was fitted independently.
    mean_weights = np.mean(np.vstack(weight_list), axis=0)
    wavelength = records[0]["wavelength"]

    weight_df = pd.DataFrame({
        "wavelength_nm": wavelength,
        "mean_fold_weight": mean_weights
    }).sort_values(
        "mean_fold_weight",
        ascending=False
    )

    weight_df.to_csv(
        OUT / "v3_mean_wavelength_weights.csv",
        index=False
    )

    print("\nTOP 10 MEAN WAVELENGTH WEIGHTS")
    print(weight_df.head(10).to_string(index=False))

    plt.figure(figsize=(12, 4))
    plt.plot(wavelength, mean_weights)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Mean fold wavelength weight")
    plt.title("Mineral-Aware PCA v3 wavelength importance")
    plt.tight_layout()
    plt.savefig(
        OUT / "v3_mean_wavelength_weights.png",
        dpi=160
    )
    plt.close()

    return X, y, confusers, wavelength


# ============================================================
# INDEPENDENT SC CHALLENGE
# ============================================================

def run_confuser_challenge(X, y, confusers, wavelength):

    if not confusers:
        print("\nNo SC spectra available for challenge.")
        return

    print("\nINDEPENDENT SC CONFUSER CHALLENGE")
    print("-" * 70)

    components = min(N_COMPONENTS, len(X) - 1, X.shape[1])

    X_sc = np.vstack([r["snv"] for r in confusers])

    # Ordinary model
    ordinary_pca = PCA(
        n_components=components,
        svd_solver="full"
    )

    Z = ordinary_pca.fit_transform(X)

    ordinary_model = create_classifier()
    ordinary_model.fit(Z, y)

    ordinary_sc = ordinary_model.predict(
        ordinary_pca.transform(X_sc)
    )

    # Mineral-aware model
    weights = calculate_weights(X, y)

    aware_pca = PCA(
        n_components=components,
        svd_solver="full"
    )

    ZA = aware_pca.fit_transform(X * np.sqrt(weights))

    aware_model = create_classifier()
    aware_model.fit(ZA, y)

    aware_sc = aware_model.predict(
        aware_pca.transform(X_sc * np.sqrt(weights))
    )

    result = []

    for i, r in enumerate(confusers):
        result.append({
            "filename": r["filename"],
            "instrument": r["instrument"],
            "location": r["location"],
            "ordinary_reference_like": int(ordinary_sc[i]),
            "aware_reference_like": int(aware_sc[i])
        })

    result_df = pd.DataFrame(result)

    result_df.to_csv(
        OUT / "v3_heldout_confuser_predictions.csv",
        index=False
    )

    print(f"SC samples: {len(confusers)}")

    print(
        f"Ordinary PCA response: {ordinary_sc.sum()}/{len(confusers)} "
        f"({ordinary_sc.mean():.2%})"
    )

    print(
        f"Mineral-Aware PCA response: {aware_sc.sum()}/{len(confusers)} "
        f"({aware_sc.mean():.2%})"
    )

    print(
        "These are lithium-reference-like response rates, not verified "
        "false-positive rates."
    )

    joblib.dump(
        {
            "version": "v3",
            "wavelengths": wavelength,
            "n_components": components,
            "ordinary_pca": ordinary_pca,
            "ordinary_classifier": ordinary_model,
            "aware_weights": weights,
            "aware_pca": aware_pca,
            "aware_classifier": aware_model,
            "preprocessing": (
                "SNV; SR-6500 percent divided by 100; "
                "ASD fractional reflectance unchanged"
            )
        },
        OUT / "mineral_aware_pca_v3_model.joblib"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("MINERAL-AWARE PCA V3")
    print("=" * 75)

    print(f"Project: {ROOT}")
    print(f"Data   : {RAW}")
    print(f"Output : {OUT}")

    records = load_dataset()

    if not records:
        raise RuntimeError("No spectra loaded")

    # Confirm common wavelength grid.
    reference_wavelength = records[0]["wavelength"]

    for r in records:
        if not np.allclose(
            r["wavelength"],
            reference_wavelength
        ):
            raise ValueError(
                f"Inconsistent wavelength grid: {r['filename']}"
            )

    print("\nWAVELENGTH GRID")
    print("-" * 70)
    print(f"Bands: {len(reference_wavelength)}")
    print(
        f"Range: {reference_wavelength[0]:.1f}–"
        f"{reference_wavelength[-1]:.1f} nm"
    )

    X, y, confusers, wavelength = run_validation(records)

    run_confuser_challenge(
        X, y, confusers, wavelength
    )

    print("\nOUTPUT FILES")
    print("-" * 70)

    for file in sorted(OUT.iterdir()):
        if file.is_file():
            print(file)

    print("\nIMPORTANT INTERPRETATION")
    print("-" * 70)
    print("TA is not guaranteed lithium-free.")
    print("SC response rates are not verified false-positive rates.")
    print("Wavelength importance does not prove a mineral fingerprint.")
    print("This is laboratory-spectrum validation, not satellite validation.")

    print("\nMINERAL-AWARE PCA V3 COMPLETED")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print("\nFATAL ERROR")
        print(f"{type(exc).__name__}: {exc}")
        print("Original spectra and workbook were not modified.")
        sys.exit(1)
