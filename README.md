# Permeability Prediction from 2D Pore Morphology via Fractal Theory and Machine Learning

This repository contains the full computational pipeline for estimating rock permeability from 2D digital thin-section images, combining fractal geometry theory with supervised machine learning classifiers.

The workflow bridges pore-scale image analysis and reservoir characterization: pore morphological descriptors extracted from segmented images are used alongside analytically derived fractal-based permeability estimates to train and evaluate binary classifiers that distinguish permeable from non-permeable rock samples.

---

## Scientific Background

Direct measurement of permeability in tight or unconventional rocks is expensive and time-consuming. This project proposes an indirect approach grounded in fractal theory: given that natural porous media exhibit self-similar spatial organization, the geometric parameters of a 2D pore network (fractal dimension, tortuosity, pore size distribution) can be used to analytically estimate 3D permeability without requiring full 3D imaging.

The analytical derivation follows a fractal capillary bundle model, in which:

- The **2D pore fractal dimension** `d_f` is computed from porosity and pore size extremes using the Euclidean embedding dimension `d_e = 2`.
- The **tortuosity fractal dimension** `D_T` is solved implicitly from a self-consistency equation (Equation 14) under physical constraints `D_T ∈ (1.0, 1.25)`.
- The **3D pore fractal dimension** `D_f` and **representative elementary volume** `V` are derived iteratively (Equations 9, 10, 13).
- **3D permeability** `K_3D` is computed analytically from the resulting fractal parameters (Equation 16), expressed in µm².

These analytical targets feed directly into the ML pipeline as training labels.

---

## Repository Structure

```
.
├── estimated_2dpermeability.py   # Fractal permeability estimation → permeability_targets.csv
├── ml_pipeline.ipynb             # Full ML pipeline (feature selection, training, evaluation)
└── README.md
```

**Data dependencies** (not included — see [Data](#data)):

```
/data/dataset.csv                                     # Morphological feature dataset (included)
/data_per_lamina/analysis/Lam_NNN_pore_analysis.json  # Per-lamina pore JSON files (not included)
```

---

## Pipeline Overview

### Stage 1 — Fractal Permeability Estimation (`estimated_2dpermeability.py`)

The following methodolgy is inspired by the referece:
```
Lei, G., Liu, T., Liao, Q., & He, X. (2023). Estimating permeability of porous media from 2D digital images. Journal of Marine Science and Engineering, 11(8), 1614.
```

Iterates over up to 100 lamina samples (`Lam_000` … `Lam_099`). For each sample:

1. Loads pore analysis JSON containing global porosity and individual pore equivalent diameters.
2. Computes the 2D pore fractal dimension `d_f` and validates it against physical bounds `[1.0, 2.0]`.
3. Solves for the tortuosity fractal dimension `D_T` via `scipy.optimize.fsolve`.
4. Derives the 3D fractal dimension `D_f` and representative volume `V`.
5. Computes `K_3D` (µm²) and its `log10` transform for regression stability.
6. Classifies each sample as **Permeável** (permeable) or **Impermeável** (non-permeable) using a fixed cutoff of `1e-6 µm²`.

**Output:** `permeability_targets.csv` with columns `lamina_id`, `d_f_2d`, `K_3D_um2`, `log10_K_3D`, `rock_class`.

---

### Stage 2 — ML Classification Pipeline (`ml_pipeline.ipynb`)

#### 1. Data Loading and Preparation
Merges the morphological feature dataset with the fractal permeability targets on `lamina_id`. Invalid samples are dropped. The binary target is `1` (permeable) / `0` (non-permeable).

**25 morphological features** are considered, capturing statistical moments (mean, coefficient of variation, skewness, kurtosis, weighted mean, P90) of:
- Circularity, Roughness, Solidity, Aspect Ratio, Bounding Box Ratio
- Roundness, Convexity, Shape Factor, Orientation Angle

#### 2. Collinearity Filter (Spearman)
Features with Spearman |ρ| > 0.90 against `porosity_percent` are removed to eliminate redundant predictors that are linearly collapsed into porosity.

#### 2-B. SMOTE Augmentation
The class-imbalanced dataset is balanced using **SMOTE** (`k_neighbors=4`) on the training features. The original dataset is preserved separately for final evaluation and SHAP analysis.

#### 3. Feature Selection — Boruta
**BorutaPy** (wrapping a Random Forest with 300 trees) is run on RobustScaler-normalized data over 100 iterations. Features are classified as Confirmed, Tentative, or Rejected based on their importance relative to shadow variables. Only **confirmed features** enter the final model.

#### 4. Model Definitions
Two classifiers are trained and compared:

| Model | Key Hyperparameters |
|---|---|
| **Random Forest** | 500 trees, `max_features='sqrt'`, `min_samples_leaf=3`, balanced class weights |
| **LightGBM** | 100 estimators, `max_depth=3`, `num_leaves=7`, Platt sigmoid calibration via 5-fold SKF |

LightGBM is wrapped in `CalibratedClassifierCV` (sigmoid method) to produce well-calibrated probability estimates.

#### 5. Cross-Validation
5-fold **StratifiedKFold** cross-validation. CV scores (ROC-AUC, F1) are computed on the augmented dataset; predicted probabilities and classification metrics are evaluated on the original (non-augmented) data. For LightGBM, the decision threshold is optimized per-fold by maximizing the Youden index (TPR − FPR). A **Wilcoxon signed-rank test** compares the two AUC distributions across folds.

#### 6–12. Evaluation and Interpretability
- Final model fit on all original data
- **MDI (Gini/Gain) importance** — normalized and compared across models
- **Permutation importance** — evaluated on a stratified 20% holdout of original data (ROC-AUC drop, 30 repeats)
- **TreeSHAP** — beeswarm plots (individual and combined) and mean |SHAP| bar comparison
- **Calibration curves** with Brier scores
- **Confusion matrices**
- **Metrics summary table** (ROC-AUC, F1, Precision, Recall, Average Precision, Brier)

All figures are saved to `outputs/` at 600 DPI.

---

## Output Files

| File | Description |
|---|---|
| `permeability_targets.csv` | Fractal permeability estimates and rock class labels |
| `outputs/02_cv_performance.png` | ROC-AUC and F1 per fold |
| `outputs/02b_boruta_importance.png` | Boruta mean importance by decision status |
| `outputs/02c_boruta_history.png` | Boruta importance trajectory across iterations |
| `outputs/03_roc_curves.png` | ROC curves — both models |
| `outputs/04_pr_curves.png` | Precision-Recall curves — both models |
| `outputs/05_mdi_importance_grouped.png` | Normalized MDI importance (grouped bars) |
| `outputs/06_permutation_importance.png` | Permutation importance on original holdout |
| `outputs/07_shap_beeswarm_rf.png` | SHAP beeswarm — Random Forest |
| `outputs/08_shap_beeswarm_lgbm.png` | SHAP beeswarm — LightGBM |
| `outputs/08_shap_beeswarm_combined.png` | SHAP beeswarm — side-by-side comparison |
| `outputs/09_shap_bar_comparison.png` | Mean \|SHAP\| bar chart — both models |
| `outputs/10_calibration_curve.png` | Probability calibration curves |
| `outputs/11_confusion_matrix.png` | Confusion matrices |
| `outputs/12_metrics_summary_table.png` | Full metrics summary table |
| `outputs/results_summary.pkl` | Serialized models, SHAP values, and all results |

---

## Data

The raw data required to run this pipeline are not publicly distributed as they are part of an ongoing research project. The expected inputs are:

- **`/dados/pfs/global/dataset.csv`** — tabular morphological descriptors, one row per lamina, with a `lamina_id` column and a `porosity_percent` column alongside the 25 pore shape features.
- **`/dados/pfs/output/Lam_NNN/analysis/Lam_NNN_pore_analysis.json`** — per-lamina JSON files containing `global.porosity_percent` and a list of pores, each with an `equivalent_diameter_um` field.

To adapt the pipeline to your own dataset, update the file paths at the top of `estimated_2dpermeability.py` and in cell 1 of `ml_pipeline.ipynb`.

---

## Installation

```bash
pip install pandas numpy matplotlib scikit-learn lightgbm shap scipy boruta imbalanced-learn seaborn
```

Python 3.9+ is recommended. All figures require a LaTeX installation for rendering (`text.usetex: True` in `rcParams`). To disable LaTeX rendering, set `"text.usetex": False` in the `plt.rcParams.update` block in cell 1 of the notebook.

---

## Usage

**Step 1 — Generate permeability targets:**
```bash
python estimated_2dpermeability.py
```
This produces `permeability_targets.csv` in the working directory.

**Step 2 — Run the ML pipeline:**

Open and execute `ml_pipeline.ipynb` sequentially in Jupyter. Figures are saved automatically to `outputs/`.

---

## License

This code is released for academic reproducibility purposes. If you use or adapt this work, please cite the associated paper.
