"""
Mineral-Aware PCA v2
--------------------
Exploratory, instrument-conscious PCA/classification benchmark.

Important scientific choices:
- Reads LAB spectra only (L, TA, SC); field spectra remain separate.
- SR-6500 "Reflect. %" values are divided by 100.
- ASD reflectance is retained as fractional reflectance.
- No instrument-specific calibration correction is invented because no confirmed
  same-specimen SR-6500/ASD pairs have been identified.
- L is treated as confirmed-lithium reference spectra.
- TA is treated as pegmatite training-area reference spectra, NOT guaranteed
  lithium-free background (some TA metadata explicitly mentions petalite).
- SC is held out as an independent spectral-confuser challenge set.
- Location-held-out CV is performed on L vs TA only.
- Wavelength weights are fitted inside each training fold to avoid leakage.
"""

from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE = PROJECT_ROOT / "data" / "lithium_spectra" / "Database"
RAW_ROOT = DATABASE / "Lab spectra" / "Raw spectra"
WORKBOOK = DATABASE / "Spectra_list_complete_fixed.xlsx"
OUTPUT = PROJECT_ROOT / "outputs" / "mineral_aware_pca_v2"

N_COMPONENTS = 10
MIN_WEIGHT = 0.25
MAX_WEIGHT = 4.0
VARIANCE_SHARE = 0.20
FISHER_SHARE = 0.80
RANDOM_STATE = 42


def normalize_name(value):
    """Normalize workbook/file names for exact filename matching."""
    name = Path(str(value)).name.strip().lower()
    if name.endswith(".txt"):
        name = name[:-4]
    return name


def parse_spectrum(path):
    """
    Read a two-column wavelength/reflectance spectrum.
    Finds the actual Wvl/Wavelength header and ignores preceding metadata.
    """
    lines = path.read_text(errors="ignore").splitlines()
    header_index = None
    header_text = ""

    for i, line in enumerate(lines):
        low = line.lower()
        has_wave = ("wavelength" in low) or re.search(r"\bwvl\b", low) is not None
        has_reflectance = ("reflect" in low)
        if has_wave and has_reflectance:
            header_index = i
            header_text = low
            break

    if header_index is None:
        raise ValueError("Could not find wavelength/reflectance header")

    rows = []
    for line in lines[header_index + 1:]:
        parts = re.split(r"[\s,;\t]+", line.strip())
        if len(parts) < 2:
            continue
        try:
            wavelength = float(parts[0])
            reflectance = float(parts[1])
        except (ValueError, TypeError):
            continue
        if np.isfinite(wavelength) and np.isfinite(reflectance):
            rows.append((wavelength, reflectance))

    if len(rows) < 100:
        raise ValueError(f"Only {len(rows)} numeric spectral rows found")

    arr = np.asarray(rows, dtype=float)
    # SR-6500 files explicitly label their second column "Reflect. %".
    if "%" in header_text:
        arr[:, 1] /= 100.0

    # Sort and remove duplicate wavelengths, retaining the first value.
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    _, unique_idx = np.unique(arr[:, 0], return_index=True)
    arr = arr[np.sort(unique_idx)]

    if np.any(np.diff(arr[:, 0]) <= 0):
        raise ValueError("Wavelength grid is not strictly increasing")
    if np.nanmin(arr[:, 1]) < -0.02 or np.nanmax(arr[:, 1]) > 1.5:
        raise ValueError(
            f"Reflectance outside expected lab range after unit handling: "
            f"{arr[:, 1].min():.4f} to {arr[:, 1].max():.4f}"
        )

    return arr[:, 0], arr[:, 1]


def load_metadata():
    if not WORKBOOK.exists():
        raise FileNotFoundError(f"Metadata workbook not found: {WORKBOOK}")

    df = pd.read_excel(WORKBOOK, sheet_name="Lab spectra")
    required = {"Spectrum name"}
    if not required.issubset(df.columns):
        raise ValueError("Lab spectra sheet must contain 'Spectrum name'")

    df = df.copy()
    df["_key"] = df["Spectrum name"].map(normalize_name)
    df = df.drop_duplicates("_key", keep="first")
    return df.set_index("_key", drop=False)


def instrument_name(metadata_row, filename):
    value = ""
    if metadata_row is not None and "Acquisition equipment" in metadata_row.index:
        value = str(metadata_row.get("Acquisition equipment", "")).strip()
    if value and value.lower() not in {"nan", "none", "—", "-"}:
        if "sr-6500" in value.lower() or "sr 6500" in value.lower():
            return "SR-6500"
        if "asd" in value.lower() or "fieldspec" in value.lower():
            return "ASD / FieldSpec"
        return value
    low = filename.lower()
    if ".sr" in low:
        return "SR-6500 (filename inferred)"
    if ".asd" in low:
        return "ASD (filename inferred)"
    return "Unknown"


def load_dataset():
    metadata = load_metadata()
    records = []
    errors = []

    for category in ("L", "TA", "SC"):
        folder = RAW_ROOT / category
        if not folder.exists():
            warnings.warn(f"Missing category folder: {folder}")
            continue

        files = sorted([p for p in folder.rglob("*") if p.is_file()])
        files = [p for p in files if p.suffix.lower() in {".txt", ".asd", ".sr"}]

        for path in files:
            try:
                wl, reflectance = parse_spectrum(path)
                key = normalize_name(path.name)
                meta = metadata.loc[key] if key in metadata.index else None
                location = ""
                if meta is not None and "Location" in meta.index:
                    location = str(meta.get("Location", "")).strip()
                if not location or location.lower() in {"nan", "none", "—", "-"}:
                    location = "UNKNOWN"

                instrument = instrument_name(meta, path.name)
                records.append({
                    "filename": path.name,
                    "path": str(path),
                    "category": category,
                    "location": location,
                    "instrument": instrument,
                    "wavelength": wl,
                    "reflectance": reflectance,
                    "metadata_match": meta is not None
                })
            except Exception as exc:
                errors.append((path.name, str(exc)))

    if not records:
        raise RuntimeError(
            "No spectra loaded. Check data/lithium_spectra/Database/"
            "Lab spectra/Raw spectra/{L,TA,SC}."
        )

    # Use the common wavelength interval and the first spectrum's grid.
    low = max(float(r["wavelength"][0]) for r in records)
    high = min(float(r["wavelength"][-1]) for r in records)
    reference = records[0]["wavelength"]
    common_wl = reference[(reference >= low) & (reference <= high)]

    X, rows = [], []
    for r in records:
        y = np.interp(common_wl, r["wavelength"], r["reflectance"])
        if not np.all(np.isfinite(y)):
            errors.append((r["filename"], "Non-finite values after interpolation"))
            continue
        X.append(y)
        rows.append({k: r[k] for k in (
            "filename", "path", "category", "location",
            "instrument", "metadata_match"
        )})

    return np.asarray(X, dtype=float), common_wl, pd.DataFrame(rows), errors


def snv_transform(X):
    """Per-spectrum standard normal variate to reduce additive/multiplicative scatter."""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std[std < 1e-10] = 1.0
    return (X - mean) / std


def fisher_scores(X, y):
    """Multi-class Fisher score calculated independently for every wavelength."""
    classes = np.unique(y)
    overall = X.mean(axis=0)
    between = np.zeros(X.shape[1], dtype=float)
    within = np.zeros(X.shape[1], dtype=float)

    for cls in classes:
        Xc = X[y == cls]
        if len(Xc) == 0:
            continue
        mc = Xc.mean(axis=0)
        between += len(Xc) * (mc - overall) ** 2
        within += ((Xc - mc) ** 2).sum(axis=0)

    score = between / (within + 1e-12)
    score[~np.isfinite(score)] = 0.0
    return score


def normalize_positive(values):
    values = np.asarray(values, dtype=float)
    values = np.maximum(values, 0)
    if values.max() <= 0:
        return np.ones_like(values)
    values = values / (values.mean() + 1e-12)
    return values


class MineralAwarePCA:
    """
    PCA with supervised wavelength weighting.
    Weights combine spectral variance and multi-class Fisher discrimination.
    """

    def __init__(self, n_components=10, variance_share=0.20,
                 fisher_share=0.80, min_weight=0.25, max_weight=4.0):
        self.n_components = n_components
        self.variance_share = variance_share
        self.fisher_share = fisher_share
        self.min_weight = min_weight
        self.max_weight = max_weight

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        variance = X.var(axis=0)
        var_score = normalize_positive(variance)
        fish_score = normalize_positive(fisher_scores(X, y))

        combined = (
            self.variance_share * var_score
            + self.fisher_share * fish_score
        )
        weights = normalize_positive(combined)
        weights = np.clip(weights, self.min_weight, self.max_weight)
        weights /= weights.mean()

        self.weights_ = weights
        self.n_features_in_ = X.shape[1]
        self.pca_ = PCA(
            n_components=min(self.n_components, X.shape[0] - 1, X.shape[1]),
            random_state=RANDOM_STATE
        )
        self.pca_.fit(X * np.sqrt(self.weights_))
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input band count differs from fitted PCA")
        return self.pca_.transform(X * np.sqrt(self.weights_))

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def evaluate_cv(X, y, groups, n_components):
    logo = LeaveOneGroupOut()
    pred_std = np.full(len(y), -1, dtype=int)
    pred_aware = np.full(len(y), -1, dtype=int)
    fold_rows = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), 1):
        if len(np.unique(y[train_idx])) < 2:
            continue

        # Standard PCA baseline.
        pca_std = PCA(n_components=min(n_components, len(train_idx) - 1, X.shape[1]))
        Z_train_std = pca_std.fit_transform(X[train_idx])
        Z_test_std = pca_std.transform(X[test_idx])
        clf_std = SVC(kernel="rbf", C=2.0, gamma="scale",
                      class_weight="balanced", random_state=RANDOM_STATE)
        clf_std.fit(Z_train_std, y[train_idx])
        pred_std[test_idx] = clf_std.predict(Z_test_std)

        # Mineral-aware PCA; wavelength weights are learned only on training data.
        pca_aware = MineralAwarePCA(n_components=n_components)
        Z_train_aware = pca_aware.fit_transform(X[train_idx], y[train_idx])
        Z_test_aware = pca_aware.transform(X[test_idx])
        clf_aware = SVC(kernel="rbf", C=2.0, gamma="scale",
                        class_weight="balanced", random_state=RANDOM_STATE)
        clf_aware.fit(Z_train_aware, y[train_idx])
        pred_aware[test_idx] = clf_aware.predict(Z_test_aware)

        fold_rows.append({
            "fold": fold,
            "held_out_location": str(groups[test_idx][0]),
            "test_samples": len(test_idx),
            "ordinary_accuracy": accuracy_score(y[test_idx], pred_std[test_idx]),
            "ordinary_f1": f1_score(y[test_idx], pred_std[test_idx], zero_division=0),
            "aware_accuracy": accuracy_score(y[test_idx], pred_aware[test_idx]),
            "aware_f1": f1_score(y[test_idx], pred_aware[test_idx], zero_division=0)
        })

    valid = (pred_std >= 0) & (pred_aware >= 0)
    if not valid.any():
        raise RuntimeError("No valid held-out predictions were generated.")

    results = {}
    for name, pred in (("Ordinary PCA", pred_std), ("Mineral-Aware PCA v2", pred_aware)):
        results[name] = {
            "accuracy": accuracy_score(y[valid], pred[valid]),
            "precision": precision_score(y[valid], pred[valid], zero_division=0),
            "recall": recall_score(y[valid], pred[valid], zero_division=0),
            "f1": f1_score(y[valid], pred[valid], zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y[valid], pred[valid]),
            "confusion_matrix": confusion_matrix(y[valid], pred[valid]).tolist(),
            "n": int(valid.sum())
        }

    predictions = pd.DataFrame({
        "true_label": y,
        "ordinary_prediction": pred_std,
        "aware_prediction": pred_aware,
        "location": groups
    })
    return results, pd.DataFrame(fold_rows), predictions, valid


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MINERAL-AWARE PCA v2 — INSTRUMENT-CONSCIOUS EXPERIMENT")
    print("=" * 72)
    print(f"Raw lab spectra: {RAW_ROOT}")
    print(f"Metadata workbook: {WORKBOOK}")

    X_raw, wavelengths, info, errors = load_dataset()
    print("\nDATA LOADING")
    print("-" * 72)
    print(f"Successfully loaded spectra : {len(info)}")
    print(f"Spectral bands               : {X_raw.shape[1]}")
    print(f"Wavelength range             : {wavelengths[0]:.1f}–{wavelengths[-1]:.1f} nm")
    print(f"Metadata filename matches    : {int(info['metadata_match'].sum())}")
    print(f"Read/quality errors          : {len(errors)}")

    print("\nSPECTRA BY REFERENCE CATEGORY")
    print("-" * 72)
    print(info["category"].value_counts().to_string())

    print("\nINSTRUMENT DISTRIBUTION BY CATEGORY")
    print("-" * 72)
    instrument_table = pd.crosstab(info["category"], info["instrument"])
    print(instrument_table.to_string())

    # Keep SC completely out of model fitting and location-held-out CV.
    train_mask = info["category"].isin(["L", "TA"]).to_numpy()
    confuser_mask = (info["category"] == "SC").to_numpy()

    X_train_raw = X_raw[train_mask]
    train_info = info.loc[train_mask].reset_index(drop=True)
    y = (train_info["category"] == "L").astype(int).to_numpy()
    groups = train_info["location"].astype(str).to_numpy()

    # SNV is applied independently to each spectrum; no across-sample fitting.
    X_train = snv_transform(X_train_raw)

    print("\nTRAINING / VALIDATION DESIGN")
    print("-" * 72)
    print(f"Confirmed-lithium reference (L): {int((y == 1).sum())}")
    print(f"Pegmatite training-area (TA)   : {int((y == 0).sum())}")
    print(f"Location groups                : {len(np.unique(groups))}")
    print(f"Independent confuser set (SC)  : {int(confuser_mask.sum())}")
    print("TA is a pegmatite reference class, not guaranteed lithium-free.")
    print("SC is excluded from fitting and held out as a challenge set.")

    results, fold_metrics, predictions, valid = evaluate_cv(
        X_train, y, groups, N_COMPONENTS
    )

    print("\nLOCATION-HELD-OUT RESULTS")
    print("-" * 72)
    for method, metrics in results.items():
        print(f"\n{method}")
        print(f"  Accuracy          : {metrics['accuracy']:.4f}")
        print(f"  Precision          : {metrics['precision']:.4f}")
        print(f"  Recall             : {metrics['recall']:.4f}")
        print(f"  F1                 : {metrics['f1']:.4f}")
        print(f"  Balanced accuracy  : {metrics['balanced_accuracy']:.4f}")
        print(f"  Confusion matrix   : {metrics['confusion_matrix']}")

    # Fit final v2 model on all L + TA references.
    final_pca = MineralAwarePCA(n_components=N_COMPONENTS)
    Z_final = final_pca.fit_transform(X_train, y)
    final_clf = SVC(kernel="rbf", C=2.0, gamma="scale",
                    class_weight="balanced", probability=True,
                    random_state=RANDOM_STATE)
    final_clf.fit(Z_final, y)

    model_bundle = {
        "model_name": "Mineral-Aware PCA v2",
        "pca": final_pca,
        "classifier": final_clf,
        "wavelengths_nm": wavelengths,
        "preprocessing": "per-spectrum SNV",
        "class_mapping": {
            1: "confirmed_lithium_reference",
            0: "pegmatite_training_area_reference"
        },
        "warning": (
            "TA is not guaranteed lithium-free. Model output is a spectral "
            "similarity/discrimination score, not proof of elemental lithium."
        )
    }
    joblib.dump(model_bundle, OUTPUT / "mineral_aware_pca_v2_model.joblib")

    # Independent confuser response: report response rate, not false-positive rate.
    if confuser_mask.any():
        X_sc = snv_transform(X_raw[confuser_mask])
        Z_sc = final_pca.transform(X_sc)
        sc_pred = final_clf.predict(Z_sc)
        sc_prob = final_clf.predict_proba(Z_sc)[:, list(final_clf.classes_).index(1)]
        sc_summary = pd.DataFrame({
            "filename": info.loc[confuser_mask, "filename"].to_numpy(),
            "location": info.loc[confuser_mask, "location"].to_numpy(),
            "predicted_lithium_reference_like": sc_pred,
            "lithium_reference_probability": sc_prob
        })
        positive_rate = float(np.mean(sc_pred == 1))
        print("\nHELD-OUT SPECTRAL-CONFUSER CHALLENGE (SC)")
        print("-" * 72)
        print(f"SC samples evaluated                 : {len(sc_pred)}")
        print(f"Predicted lithium-reference-like     : {int((sc_pred == 1).sum())}")
        print(f"Confuser positive-response rate      : {positive_rate:.2%}")
        print("This is a response rate, NOT a confirmed false-positive rate.")
        sc_summary.to_csv(OUTPUT / "heldout_confuser_predictions.csv", index=False)

    # Save wavelength importance and all terminal metrics.
    weight_df = pd.DataFrame({
        "wavelength_nm": wavelengths,
        "variance_fisher_weight": final_pca.weights_
    }).sort_values("variance_fisher_weight", ascending=False)
    weight_df.to_csv(OUTPUT / "v2_wavelength_weights.csv", index=False)

    predictions.to_csv(OUTPUT / "location_heldout_predictions.csv", index=False)
    fold_metrics.to_csv(OUTPUT / "location_heldout_fold_metrics.csv", index=False)
    instrument_table.to_csv(OUTPUT / "instrument_by_category.csv")

    summary_rows = []
    for method, m in results.items():
        summary_rows.append({"method": method, **{
            k: m[k] for k in (
                "accuracy", "precision", "recall", "f1",
                "balanced_accuracy", "n"
            )
        }})
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "comparison_summary.csv", index=False)

    if errors:
        pd.DataFrame(errors, columns=["filename", "error"]).to_csv(
            OUTPUT / "loading_errors.csv", index=False
        )

    # Weight plot.
    plt.figure(figsize=(12, 4))
    plt.plot(wavelengths, final_pca.weights_, linewidth=0.8)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Learned wavelength weight")
    plt.title("Mineral-Aware PCA v2 — Wavelength Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT / "v2_wavelength_weights.png", dpi=160)
    plt.close()

    top = weight_df.head(12)
    print("\nTOP 12 LEARNED WAVELENGTHS")
    print("-" * 72)
    print(top.to_string(index=False, formatters={
        "wavelength_nm": "{:.1f}".format,
        "variance_fisher_weight": "{:.4f}".format
    }))

    print("\nOUTPUTS")
    print("-" * 72)
    for name in (
        "mineral_aware_pca_v2_model.joblib",
        "comparison_summary.csv",
        "location_heldout_fold_metrics.csv",
        "location_heldout_predictions.csv",
        "instrument_by_category.csv",
        "v2_wavelength_weights.csv",
        "v2_wavelength_weights.png",
        "heldout_confuser_predictions.csv"
    ):
        path = OUTPUT / name
        if path.exists():
            print(f"- {path}")

    print("\nSCIENTIFIC LIMITATIONS")
    print("-" * 72)
    print("1. No same-specimen cross-instrument pairs were confirmed.")
    print("2. No instrument-specific calibration correction was applied.")
    print("3. TA can include petalite-bearing material; it is not a clean negative class.")
    print("4. SC response rate is not a verified false-positive rate.")
    print("5. This is a lab-spectrum experiment, not satellite validation.")
    print("6. Higher v2 metrics are not guaranteed; compare both methods empirically.")
    print("=" * 72)


if __name__ == "__main__":
    main()
