# Standalone Mineral-Aware PCA experiment

This folder is intentionally independent of the main `Mineral-Detection-SAKEC` repo.

## 1. Dataset folders

Copy the lithium dataset's **Lab spectra / Raw spectra** files into:

```text
data/reference_spectra/
  L/    # L.Spd... = spodumene, L.Lep... = lepidolite, L.Pet... = petalite
  SC/   # SC... = spectral confusion samples
  TA/   # TA... = training-area/background samples
```

Keep original filenames. The loader uses the filename prefixes to assign labels.
Do not use continuum-removed spectra as the primary PCA input; start with raw reflectance.

## 2. Install on Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Test the code first

```powershell
python run_experiment.py --demo
```

This checks that the pipeline runs. Demo spectra are artificial and are not evidence of mineral detection performance.

## 4. Run on your real data

```powershell
python run_experiment.py --data data/reference_spectra --components 10
```

To align the lab spectra to Hyperion's actual usable band centres:
```powershell
python run_experiment.py --data data/reference_spectra --target-wavelengths path\to\hyperion_wavelengths.npy --components 10
```

Use the actual wavelength array, not an assumed evenly spaced grid. This script linearly interpolates laboratory spectra to the requested wavelength centres. For a final sensor-grade workflow, use sensor spectral response functions if available.

## 5. Outputs

`outputs/` contains:
- `comparison_metrics.csv`
- `wavelength_importance.csv`
- `reference_spectra.png`
- `wavelength_weights.png`
- `reconstruction_comparison.png`
- saved PCA model files (`.joblib`)

## 6. What the algorithm does

For every wavelength:
- calculate total spectral variance;
- calculate a Fisher-style score measuring between-class separation relative to within-class variation;
- combine them: `score = 0.25 * normalized_variance + 0.75 * normalized_fisher`;
- convert the score into a bounded positive weight;
- multiply each wavelength by the square root of its weight, then fit ordinary linear PCA.

The labels are used to calculate weights, so this is **supervised wavelength weighting followed by PCA**, not purely unsupervised PCA. The PCA projection itself is still linear.

## 7. Important limitations

- The first experiment uses one spectrum per sample, not the main project's 16x16 spatial patches. This isolates wavelength weighting and makes it easy to test.
- The reported reconstruction metrics are in-sample diagnostics, not an unbiased accuracy score. Add specimen-level train/test splitting once you have enough distinct samples.
- Need multiple independent samples for each mineral and confuser/background class. One spodumene spectrum is not enough to calculate reliable mineral-aware weights.
- Laboratory reflectance is not identical to satellite reflectance. Atmosphere, illumination, mixed pixels, sensor noise and spectral response must be considered.
- Treat the output as mineral spectral relevance / exploration evidence, not proof of lithium concentration or a confirmed deposit.


Dataset Setup

The reference spectral dataset is not included in this repository because of its size and/or distribution restrictions.

Required directory structure

After obtaining the dataset, arrange the files as follows:

data/
└── reference_spectra/
    ├── L/
    │   ├── Spodumene/
    │   ├── Lepidolite/
    │   └── Petalite/
    ├── SC/
    └── TA/

The directory should contain the original spectral .txt files required by the experiment.

Dataset acquisition

Obtain the original spectral dataset from the project team or the authorized dataset source. Follow the applicable access and redistribution conditions.

dataset link:-
https://drive.google.com/file/d/1eApAjG4LYQ2t072P-H4yxF1pGR_fsd0J/view?usp=sharing


Commands to run camparision:-
python compare_pca_classifiers.py --metadata "data\lithium_spectra\Database\Spectra_list_complete_fixed.xlsx" --components 10 --region full
python compare_pca_classifiers.py --metadata "data\lithium_spectra\Database\Spectra_list_complete_fixed.xlsx" --components 10 --region swir