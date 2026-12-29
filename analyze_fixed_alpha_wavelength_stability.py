
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneGroupOut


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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "fixed_alpha_wavelength_stability"
)

WAVELENGTH_MIN = 350
WAVELENGTH_MAX = 2500

COMMON_WAVELENGTHS = np.arange(
    WAVELENGTH_MIN,
    WAVELENGTH_MAX + 1,
    1,
    dtype=float,
)

# Analyze the best fixed-alpha strategy.
ALPHA = 0.75

WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0

MIN_REFLECTANCE_POINTS = 100

TOP_PERCENT = 1.0
TOP_N = max(
    1,
    int(np.ceil(len(COMMON_WAVELENGTHS) * TOP_PERCENT / 100)),
)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def normalize_token(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = re.sub(
        r"\.(txt|sr|asd|csv|xlsx|xls)$",
        "",
        value,
        flags=re.IGNORECASE,
    )

    return re.sub(r"[^a-z0-9]", "", value)


def parse_numeric_values(line):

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
# Same parsing and normalization as fixed-alpha experiment
# ============================================================

def read_spectrum(file_path):

    lines = file_path.read_text(
        encoding="latin-1",
        errors="ignore",
    ).splitlines()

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

    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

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

    valid = (
        (wavelengths >= WAVELENGTH_MIN)
        & (wavelengths <= WAVELENGTH_MAX)
    )

    wavelengths = wavelengths[valid]
    reflectance = reflectance[valid]

    if len(wavelengths) < MIN_REFLECTANCE_POINTS:
        raise ValueError("Insufficient common-range data")

    interpolated = np.interp(
        COMMON_WAVELENGTHS,
        wavelengths,
        reflectance,
    )

    return interpolated, instrument


# ============================================================
# SNV
# ============================================================

def apply_snv(spectrum):

    mean = np.mean(spectrum)
    std = np.std(spectrum)

    if std < 1e-12:
        raise ValueError("Near-zero spectrum standard deviation")

    return (spectrum - mean) / std


# ============================================================
# METADATA
# Same location matching logic as fixed-alpha experiment
# ============================================================

def load_metadata(metadata_path):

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
        raise ValueError("No usable location metadata found")

    return records


def find_location(file_path, metadata_records):

    filename = normalize_token(file_path.name)
    stem = normalize_token(file_path.stem)

    candidates = set()

    for record in metadata_records:

        matched = False

        for token in record["tokens"]:

            if token == filename or token == stem:
                matched = True
                break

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
                f"Could not find raw folder for {class_name}"
            )

        def folder_score(folder):

            path_text = str(folder).lower()

            score = 0

            if "lab spectra" in path_text:
                score += 100

            if "raw spectra" in path_text:
                score += 100

            if "field spectra" in path_text:
                score += 20

            if folder.parent.name.lower() == "raw":
                score += 50

            file_count = sum(
                1 for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {".txt", ".sr", ".asd"}
            )

            return score, file_count

        found[class_name] = max(
            matches,
            key=folder_score,
        )

        print(
            f"Selected RAW {class_name}: {found[class_name]}"
        )

    return found


def load_dataset(data_root, metadata_records):

    class_dirs = find_class_directories(data_root)

    X = []
    y = []
    groups = []
    filenames = []
    instruments = []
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

        print(f"\nScanning {class_name}: {len(files)} files")

        for file_path in files:

            try:

                spectrum, instrument = read_spectrum(file_path)

                # SC is counted but excluded from binary analysis.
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

                y.append(
                    1 if class_name == "L" else 0
                )

                groups.append(location)
                filenames.append(file_path.name)
                instruments.append(instrument)

                class_counts[class_name] += 1
                instrument_counts[instrument] += 1

            except Exception as exc:

                errors.append({
                    "file": str(file_path),
                    "error": str(exc),
                    "class": class_name,
                })

    if not X:
        raise ValueError("No usable L/TA spectra loaded")

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        np.asarray(groups, dtype=str),
        filenames,
        instruments,
        class_counts,
        instrument_counts,
        errors,
    )


# ============================================================
# WEIGHT CALCULATION
# Exactly matches fixed-alpha implementation
# ============================================================

def minmax_normalize(values):

    values = np.asarray(values, dtype=float)

    low = np.min(values)
    high = np.max(values)

    if high - low < 1e-12:
        return np.zeros_like(values)

    return (values - low) / (high - low)


def calculate_variance_score(X_train):

    variance = np.var(X_train, axis=0)

    return minmax_normalize(variance)


def calculate_fisher_score(X_train, y_train):

    X_lithium = X_train[y_train == 1]
    X_ta = X_train[y_train == 0]

    if len(X_lithium) == 0 or len(X_ta) == 0:
        raise ValueError(
            "Both classes are required for Fisher score"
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

    variance_score = calculate_variance_score(X_train)
    fisher_score = calculate_fisher_score(
        X_train,
        y_train,
    )

    combined = (
        alpha * variance_score
        + (1.0 - alpha) * fisher_score
    )

    weights = (
        WEIGHT_MIN
        + combined * (WEIGHT_MAX - WEIGHT_MIN)
    )

    weights = weights / np.mean(weights)

    return variance_score, fisher_score, combined, weights


# ============================================================
# WAVELENGTH STABILITY ANALYSIS
# ============================================================

def run_stability_analysis(X, y, groups):

    logo = LeaveOneGroupOut()

    fold_records = []
    fold_top_records = []

    variance_matrix = []
    fisher_matrix = []
    combined_matrix = []
    weight_matrix = []

    unique_locations = np.unique(groups)

    print("\n" + "=" * 75)
    print("WAVELENGTH STABILITY ANALYSIS")
    print("=" * 75)

    for fold_number, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups),
        start=1,
    ):

        X_train = X[train_idx]
        y_train = y[train_idx]

        held_location = str(groups[test_idx][0])

        print(
            f"\nFold {fold_number}/{len(unique_locations)}: "
            f"{held_location}"
        )

        print(
            f"Training samples: {len(train_idx)} | "
            f"Held-out samples: {len(test_idx)}"
        )

        if len(np.unique(y_train)) < 2:
            print("WARNING: Training split has one class. Skipped.")
            continue

        (
            variance_score,
            fisher_score,
            combined_score,
            weights,
        ) = calculate_weights(
            X_train,
            y_train,
            ALPHA,
        )

        variance_matrix.append(variance_score)
        fisher_matrix.append(fisher_score)
        combined_matrix.append(combined_score)
        weight_matrix.append(weights)

        # Rank wavelengths by each importance measure.
        top_variance = np.argsort(
            variance_score
        )[-TOP_N:]

        top_fisher = np.argsort(
            fisher_score
        )[-TOP_N:]

        top_combined = np.argsort(
            weights
        )[-TOP_N:]

        for index in top_variance:

            fold_top_records.append({
                "fold": fold_number,
                "held_out_location": held_location,
                "importance_type": "Variance",
                "wavelength_nm": COMMON_WAVELENGTHS[index],
                "importance_score": variance_score[index],
                "weight": weights[index],
            })

        for index in top_fisher:

            fold_top_records.append({
                "fold": fold_number,
                "held_out_location": held_location,
                "importance_type": "Fisher",
                "wavelength_nm": COMMON_WAVELENGTHS[index],
                "importance_score": fisher_score[index],
                "weight": weights[index],
            })

        for index in top_combined:

            fold_top_records.append({
                "fold": fold_number,
                "held_out_location": held_location,
                "importance_type": "Combined_75_25",
                "wavelength_nm": COMMON_WAVELENGTHS[index],
                "importance_score": combined_score[index],
                "weight": weights[index],
            })

        fold_records.append({
            "fold": fold_number,
            "held_out_location": held_location,
            "train_samples": len(train_idx),
            "held_out_samples": len(test_idx),
            "train_L": int(np.sum(y_train == 1)),
            "train_TA": int(np.sum(y_train == 0)),
            "variance_mean": float(np.mean(variance_score)),
            "fisher_mean": float(np.mean(fisher_score)),
            "combined_mean": float(np.mean(combined_score)),
            "weight_mean": float(np.mean(weights)),
            "weight_min": float(np.min(weights)),
            "weight_max": float(np.max(weights)),
        })

        print(
            f"Top {TOP_N} wavelengths recorded for "
            "variance, Fisher and combined importance."
        )

    if not weight_matrix:
        raise ValueError("No valid location folds were analyzed")

    return (
        np.asarray(variance_matrix),
        np.asarray(fisher_matrix),
        np.asarray(combined_matrix),
        np.asarray(weight_matrix),
        pd.DataFrame(fold_records),
        pd.DataFrame(fold_top_records),
    )


# ============================================================
# SUMMARY TABLES
# ============================================================

def build_wavelength_summary(
    variance_matrix,
    fisher_matrix,
    combined_matrix,
    weight_matrix,
):

    records = []

    for index, wavelength in enumerate(COMMON_WAVELENGTHS):

        variance_values = variance_matrix[:, index]
        fisher_values = fisher_matrix[:, index]
        combined_values = combined_matrix[:, index]
        weight_values = weight_matrix[:, index]

        records.append({

            "wavelength_nm": wavelength,

            "variance_mean": np.mean(variance_values),
            "variance_std": np.std(variance_values),

            "fisher_mean": np.mean(fisher_values),
            "fisher_std": np.std(fisher_values),

            "combined_mean": np.mean(combined_values),
            "combined_std": np.std(combined_values),

            "weight_mean": np.mean(weight_values),
            "weight_std": np.std(weight_values),

            "weight_min_across_folds": np.min(weight_values),
            "weight_max_across_folds": np.max(weight_values),

            "weight_cv_percent": (
                np.std(weight_values)
                / (np.mean(weight_values) + 1e-12)
            ) * 100,
        })

    summary = pd.DataFrame(records)

    # Top 1% selection frequency for each importance type.
    top_counts = {}

    for importance_type in [
        "Variance",
        "Fisher",
        "Combined_75_25",
    ]:

        counts = np.zeros(
            len(COMMON_WAVELENGTHS),
            dtype=int,
        )

        for fold_scores in (
            variance_matrix
            if importance_type == "Variance"
            else fisher_matrix
            if importance_type == "Fisher"
            else combined_matrix
        ):

            top_indices = np.argsort(fold_scores)[-TOP_N:]

            counts[top_indices] += 1

        top_counts[importance_type] = counts

    summary["variance_top1_frequency"] = (
        top_counts["Variance"]
    )

    summary["fisher_top1_frequency"] = (
        top_counts["Fisher"]
    )

    summary["combined_top1_frequency"] = (
        top_counts["Combined_75_25"]
    )

    summary["combined_top1_frequency_percent"] = (
        summary["combined_top1_frequency"]
        / len(weight_matrix)
        * 100
    )

    return summary


# ============================================================
# PLOTS
# ============================================================

def create_plots(summary, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Plot 1: Mean wavelength importance
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        summary["wavelength_nm"],
        summary["variance_mean"],
        label="Variance",
        linewidth=1,
    )

    ax.plot(
        summary["wavelength_nm"],
        summary["fisher_mean"],
        label="Fisher",
        linewidth=1,
    )

    ax.plot(
        summary["wavelength_nm"],
        summary["combined_mean"],
        label="Combined 75/25",
        linewidth=1.2,
    )

    ax.set_title("Mean Wavelength Importance Across Location Folds")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalized importance score")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "mean_wavelength_importance.png",
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot 2: Mean combined PCA weights
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        summary["wavelength_nm"],
        summary["weight_mean"],
        linewidth=1,
    )

    ax.fill_between(
        summary["wavelength_nm"],
        summary["weight_mean"] - summary["weight_std"],
        summary["weight_mean"] + summary["weight_std"],
        alpha=0.2,
        label="Mean ± 1 standard deviation",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
        label="Average normalized weight",
    )

    ax.set_title("75/25 Mineral-Aware PCA Weight Stability")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Wavelength weight")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "combined_weight_stability.png",
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot 3: Top 1% stability frequency
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        summary["wavelength_nm"],
        summary["combined_top1_frequency"],
        linewidth=1,
    )

    ax.set_title(
        "Top 1% Combined-Importance Wavelength Frequency Across Folds"
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Number of folds in top 1%")

    ax.set_ylim(
        0,
        max(1, int(summary["combined_top1_frequency"].max())) + 1,
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "combined_top1_stability.png",
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot 4: Top 30 mean combined weights
    # --------------------------------------------------------

    top = summary.nlargest(
        30,
        "weight_mean",
    ).sort_values("wavelength_nm")

    fig, ax = plt.subplots(figsize=(14, 7))

    ax.bar(
        top["wavelength_nm"].astype(int).astype(str),
        top["weight_mean"],
    )

    ax.set_title("Top 30 Mean 75/25 PCA Wavelength Weights")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Mean weight")

    ax.tick_params(
        axis="x",
        rotation=75,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "top30_combined_wavelengths.png",
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Analyze wavelength importance and stability "
            "for 75/25 Mineral-Aware PCA."
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=str(DEFAULT_METADATA),
    )

    args = parser.parse_args()

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )

    print("=" * 75)
    print("FIXED-ALPHA WAVELENGTH STABILITY ANALYSIS")
    print("=" * 75)

    print(f"Data: {args.data}")
    print(f"Metadata: {args.metadata}")
    print(f"Variance contribution: {ALPHA * 100:.0f}%")
    print(f"Fisher contribution: {(1 - ALPHA) * 100:.0f}%")
    print(f"Top wavelength threshold: {TOP_PERCENT}%")
    print(f"Top wavelengths per fold: {TOP_N}")

    try:

        print("\nLoading metadata...")

        metadata_records = load_metadata(
            args.metadata
        )

        print(
            f"Metadata records: {len(metadata_records)}"
        )

        print("\nLoading spectra...")

        (
            X,
            y,
            groups,
            filenames,
            instruments,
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
    print("DATASET SUMMARY")
    print("=" * 75)

    print(f"Usable L/TA spectra: {len(X)}")
    print(f"L spectra: {np.sum(y == 1)}")
    print(f"TA spectra: {np.sum(y == 0)}")
    print(f"SC spectra discovered: {class_counts['SC']}")
    print(f"Locations: {len(np.unique(groups))}")
    print(f"Wavelength bands: {X.shape[1]}")
    print(f"ASD spectra: {instrument_counts['ASD']}")
    print(f"SR-6500 spectra: {instrument_counts['SR-6500']}")
    print(f"Loading/matching errors: {len(errors)}")

    if errors:

        print("\nLoading errors:")

        for error in errors[:10]:

            print(
                f"  {Path(error['file']).name}: "
                f"{error['error']}"
            )

    if len(np.unique(groups)) < 3:
        print("\nFATAL ERROR: At least 3 locations are required.")
        sys.exit(1)

    if len(np.unique(y)) < 2:
        print("\nFATAL ERROR: Both L and TA classes are required.")
        sys.exit(1)

    print("\nCalculating fold-specific wavelength importance...")

    (
        variance_matrix,
        fisher_matrix,
        combined_matrix,
        weight_matrix,
        fold_summary,
        fold_top,
    ) = run_stability_analysis(
        X,
        y,
        groups,
    )

    summary = build_wavelength_summary(
        variance_matrix,
        fisher_matrix,
        combined_matrix,
        weight_matrix,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save complete wavelength-level results.
    summary.to_csv(
        OUTPUT_DIR / "wavelength_stability_summary.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT_DIR / "fold_weight_summary.csv",
        index=False,
    )

    fold_top.to_csv(
        OUTPUT_DIR / "fold_top_wavelengths.csv",
        index=False,
    )

    # Save loading errors.
    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR / "loading_errors.csv",
        index=False,
    )

    # Save only the most stable combined wavelengths.
    stable = summary.sort_values(
        [
            "combined_top1_frequency",
            "weight_mean",
        ],
        ascending=False,
    )

    stable.head(100).to_csv(
        OUTPUT_DIR / "top100_stable_wavelengths.csv",
        index=False,
    )

    create_plots(
        summary,
        OUTPUT_DIR,
    )

    # ========================================================
    # TERMINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("WAVELENGTH STABILITY RESULTS")
    print("=" * 75)

    print(f"Valid location folds: {len(weight_matrix)}")
    print(f"Top 1% wavelengths per fold: {TOP_N}")

    print("\nTOP 20 BY MEAN COMBINED WEIGHT")
    print("-" * 75)

    top_mean = summary.nlargest(
        20,
        "weight_mean",
    )

    print(
        top_mean[
            [
                "wavelength_nm",
                "weight_mean",
                "weight_std",
                "combined_top1_frequency",
                "combined_top1_frequency_percent",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nTOP 20 BY STABILITY FREQUENCY")
    print("-" * 75)

    top_stable = stable.head(20)

    print(
        top_stable[
            [
                "wavelength_nm",
                "weight_mean",
                "weight_std",
                "combined_top1_frequency",
                "combined_top1_frequency_percent",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nFOLD SUMMARY")
    print("-" * 75)

    print(
        fold_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nOUTPUT FILES")
    print("-" * 75)

    output_files = [
        "wavelength_stability_summary.csv",
        "fold_weight_summary.csv",
        "fold_top_wavelengths.csv",
        "top100_stable_wavelengths.csv",
        "loading_errors.csv",
        "mean_wavelength_importance.png",
        "combined_weight_stability.png",
        "combined_top1_stability.png",
        "top30_combined_wavelengths.png",
    ]

    for filename in output_files:
        print(OUTPUT_DIR / filename)

    print("\n" + "=" * 75)
    print("WAVELENGTH STABILITY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
