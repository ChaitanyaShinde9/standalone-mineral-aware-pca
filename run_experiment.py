from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA




def read_spectrum(path):
    from pathlib import Path
    import numpy as np

    path = Path(path)

    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    filename = path.name.lower()

    # Identify the file format.
    is_sr6500 = filename.endswith(".sr.txt")

    wavelengths = []
    reflectance = []

    for line in lines:
        parts = line.strip().replace(",", " ").split()

        if len(parts) < 2:
            continue

        try:
            wavelength = float(parts[0])
            value = float(parts[1])
        except ValueError:
            continue

        # Accept only actual spectral measurements.
        if 350 <= wavelength <= 2500:
            wavelengths.append(wavelength)
            reflectance.append(value)

    wavelengths = np.asarray(wavelengths, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if len(wavelengths) == 0:
        raise ValueError(
            f"{path.name}: no valid spectral measurements"
        )

    if len(wavelengths) != 2151:
        raise ValueError(
            f"{path.name}: expected 2151 bands, "
            f"found {len(wavelengths)}"
        )

    if not np.all(np.diff(wavelengths) > 0):
        raise ValueError(
            f"{path.name}: wavelengths are not strictly increasing"
        )

    # SR-6500 reflectance is stored as percentage.
    # ASD reflectance is already decimal.
    if is_sr6500:
        reflectance = reflectance / 100.0

    if not np.all(np.isfinite(reflectance)):
        raise ValueError(
            f"{path.name}: non-finite reflectance values"
        )

    if np.any(reflectance < 0) or np.any(reflectance > 1):
        raise ValueError(
            f"{path.name}: reflectance outside 0-1 after normalization"
        )

    return wavelengths, reflectance




def label_from_filename(path):
    n = Path(path).name.lower()
    if re.search(r"(^|[._-])spd([._-]|$)", n): return "spodumene"
    if re.search(r"(^|[._-])lep([._-]|$)", n): return "lepidolite"
    if re.search(r"(^|[._-])pet([._-]|$)", n): return "petalite"
    if n.startswith("sc."): return "spectral_confuser"
    if n.startswith("ta."): return "training_area_background"
    raise ValueError(
        f"Unknown filename class: {Path(path).name}"
    )

def load_dataset(folder, target_wavelengths=None):
    paths = sorted(Path(folder).rglob("*.txt"))
    if not paths: raise FileNotFoundError(f"No .txt spectra found in {folder}")
    rows, labels, names = [], [], []
    for p in paths:
        try:
            label = label_from_filename(p)
            wl, refl = read_spectrum(p)
            rows.append((wl, refl)); labels.append(label); names.append(p.name)
        except ValueError as e:
            print("Skipping:", e)
    if len(rows) < 3:
        raise ValueError("Need at least 3 valid spectra; one spectrum alone cannot support PCA.")
    grid = np.asarray(target_wavelengths if target_wavelengths is not None else rows[0][0], float)
    X = []
    for (wl, refl), name in zip(rows, names):
        if grid.min() < wl.min() or grid.max() > wl.max():
            raise ValueError(f"{name} does not cover the full requested wavelength grid.")
        X.append(np.interp(grid, wl, refl))
    return np.asarray(X), np.asarray(labels), names, grid



def normalize01(x):
    x = np.asarray(x, dtype=float)

    lo = np.min(x)
    hi = np.max(x)

    if hi > lo:
        return (x - lo) / (hi - lo)

    return np.zeros_like(x)


def wavelength_weights(
    X,
    y,
    alpha=1/3,
    beta=1/3,
    gamma=1/3
):
    lithium_classes = [
        "spodumene",
        "lepidolite",
        "petalite"
    ]

    # Objective 1: Lithium vs non-lithium
    y_detection = np.where(
        np.isin(y, lithium_classes),
        "lithium",
        "non_lithium"
    )

    # Objective 2: Separation among lithium minerals
    lithium_mask = np.isin(y, lithium_classes)

    X_lithium = X[lithium_mask]
    y_lithium = y[lithium_mask]

    if len(np.unique(y_detection)) < 2:
        raise ValueError("Need both lithium and non-lithium samples.")

    if len(np.unique(y_lithium)) < 2:
        raise ValueError("Need at least two lithium mineral classes.")

    # Fisher score calculation
    def calculate_fisher(data, labels):

        grand_mean = data.mean(axis=0)

        between = np.zeros(data.shape[1])
        within = np.zeros(data.shape[1])

        for c in np.unique(labels):

            xc = data[labels == c]

            class_mean = xc.mean(axis=0)

            between += len(xc) * (
                class_mean - grand_mean
            ) ** 2

            within += (
                (xc - class_mean) ** 2
            ).sum(axis=0)

        return (
            between / len(data)
        ) / (
            within / len(data) + 1e-10
        )

    # Calculate three importance factors
    variance = X.var(axis=0)

    fisher_detection = calculate_fisher(
        X,
        y_detection
    )

    fisher_mineral = calculate_fisher(
        X_lithium,
        y_lithium
    )

    # Normalize independently
    variance_norm = normalize01(variance)

    detection_norm = normalize01(
        fisher_detection
    )

    mineral_norm = normalize01(
        fisher_mineral
    )

    # Combined mineral-aware importance
    score = (
        alpha * variance_norm
        + beta * detection_norm
        + gamma * mineral_norm
    )

    # Convert importance scores into PCA weights
    weights = 0.25 + 3.75 * score

    weights /= weights.mean()

    return (
        variance,
        fisher_detection,
        fisher_mineral,
        score,
        weights
    )



class MineralAwarePCA:

    def __init__(
        self,
        n_components=10,
        alpha=1/3,
        beta=1/3,
        gamma=1/3
    ):
        self.n_components = n_components
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def fit(self, X, y):

        self.weights_info_ = wavelength_weights(
            X,
            y,
            self.alpha,
            self.beta,
            self.gamma
        )

        (
            self.variance_,
            self.fisher_detection_,
            self.fisher_mineral_,
            self.importance_,
            self.weights_
        ) = self.weights_info_

        n = min(
            self.n_components,
            X.shape[0] - 1,
            X.shape[1]
        )

        if n < 1:
            raise ValueError(
                "Need at least two training spectra."
            )

        self.pca_ = PCA(
            n_components=n,
            svd_solver="full"
        )

        self.pca_.fit(
            X * np.sqrt(self.weights_)
        )

        return self

    def transform(self, X):
        return self.pca_.transform(
            X * np.sqrt(self.weights_)
        )

    def inverse_transform(self, Z):
        return (
            self.pca_.inverse_transform(Z)
            / np.sqrt(self.weights_)
        )


    def transform(self, X):
        return self.pca_.transform(X * np.sqrt(self.weights_))

    def inverse_transform(self, Z):
        return self.pca_.inverse_transform(Z) / np.sqrt(self.weights_)


def sam_mean(X, R):
    dot = np.sum(X * R, axis=1)
    den = np.linalg.norm(X, axis=1) * np.linalg.norm(R, axis=1)
    return float(np.mean(np.arccos(np.clip(dot / (den + 1e-12), -1, 1))))


def demo_data():
    """Artificial test data only; not real mineral spectra or accuracy evidence."""
    rng = np.random.default_rng(4)
    wl = np.arange(400., 2401., 5.)
    X, y, names = [], [], []
    centers = {"spodumene":[950,1400,1900,2200],
               "lepidolite":[550,1410,2200,2340],
               "petalite":[980,1910,2205,2330],
               "spectral_confuser":[700,1200,1700,2100],
               "training_area_background":[600,1000,1800,2250]}
    for label, peaks in centers.items():
        for i in range(10):
            s = np.full(len(wl), .38)
            for c in peaks:
                s -= .035*np.exp(-.5*((wl-(c+rng.normal(0,3)))/20)**2)
            s += rng.normal(0,.002,len(wl))
            X.append(s); y.append(label); names.append(f"DEMO_{label}_{i}")
    return np.array(X), np.array(y), names, wl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/reference_spectra")
    ap.add_argument("--target-wavelengths", default=None, help="Optional .npy wavelength array, e.g. Hyperion centres")
    ap.add_argument("--components", type=int, default=10)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    out = Path("outputs"); out.mkdir(exist_ok=True)

    if args.demo:
        X, y, names, wl = demo_data()
        print("DEMO ONLY: artificial spectra, not evidence of mineral detection.")
    else:
        target = np.load(args.target_wavelengths) if args.target_wavelengths else None
        X, y, names, wl = load_dataset(args.data, target)

    print(f"Loaded {len(X)} spectra x {X.shape[1]} bands")
    print("Class counts:", dict(zip(*np.unique(y, return_counts=True))))
    n = min(args.components, len(X)-1, X.shape[1])

    # Baseline ordinary PCA
    base = PCA(n_components=n, svd_solver="full").fit(X)
    X_base = base.inverse_transform(base.transform(X))

    # Mineral-aware weighted PCA
    aware = MineralAwarePCA(n).fit(X, y)
    X_aware = aware.inverse_transform(aware.transform(X))

    results = []
    for name, model, recon in [
        ("ordinary_pca", base, X_base),
        ("mineral_aware_weighted_pca", aware.pca_, X_aware)
    ]:
        results.append({
            "method": name,
            "components": model.n_components_,
            "explained_variance_ratio_sum": model.explained_variance_ratio_.sum(),
            "reconstruction_rmse": np.sqrt(np.mean((X-recon)**2)),
            "mean_sam_radians": sam_mean(X, recon)
        })
    pd.DataFrame(results).to_csv(out/"comparison_metrics.csv", index=False)

    importance_df = pd.DataFrame({
        "wavelength_nm": wl,
        "variance": aware.variance_,
        "fisher_detection": aware.fisher_detection_,
        "fisher_mineral": aware.fisher_mineral_,
        "combined_importance": aware.importance_,
        "weight": aware.weights_
    })

    importance_df.to_csv(
        "outputs/wavelength_importance.csv",
        index=False
    )

    plt.figure(figsize=(11,4))
    for c in np.unique(y): plt.plot(wl, X[y==c].mean(axis=0), label=c)
    plt.xlabel("Wavelength (nm)"); plt.ylabel("Reflectance (0-1)")
    plt.title("Mean reference spectra by class"); plt.legend()
    plt.tight_layout(); plt.savefig(out/"reference_spectra.png", dpi=150); plt.close()

    plt.figure(figsize=(11,4))
    plt.plot(wl, aware.weights_)

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Weight")
    plt.title("Mineral-aware wavelength weights")

    plt.tight_layout()
    plt.savefig(out/"wavelength_weights.png", dpi=150)
    plt.close()

    i = 0
    plt.figure(figsize=(11,4))
    plt.plot(wl, X[i], label="Original")
    plt.plot(wl, X_base[i], label="Ordinary PCA")
    plt.plot(wl, X_aware[i], label="Mineral-aware PCA")
    plt.xlabel("Wavelength (nm)"); plt.ylabel("Reflectance")
    plt.title(f"Reconstruction example: {names[i]}"); plt.legend()
    plt.tight_layout(); plt.savefig(out/"reconstruction_comparison.png", dpi=150); plt.close()

    joblib.dump(aware, out/"mineral_aware_pca.joblib")
    joblib.dump(base, out/"ordinary_pca.joblib")
    print(pd.DataFrame(results).to_string(index=False))
    print("Saved CSVs, plots and fitted models in outputs/")


if __name__ == "__main__":
    main()
