# DS 4021: Kepler Objects of Interest (KOI) Classification Project

## Repository Contents

This repository holds the data, preprocessing script, and modeling notebooks for classifying Kepler Objects of Interest (KOIs) into `CONFIRMED`, `CANDIDATE`, and `FALSE POSITIVE` dispositions using transit and stellar measurements from the NASA Exoplanet Archive (`https://exoplanetarchive.ipac.caltech.edu`, exported `2026-11-17`).

## Section 1: Software and Platform

- Operating System: Linux (`x86_64`)
- Python: `3.14.9`
- Notebooks: Jupyter (`nbconvert 7.17.1`, `ipykernel 7.3.0`)
- Core Packages: `numpy 2.5.3`, `pandas 3.0.5`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `torch 2.14.0+cu130`

## Section 2: Map of Documentation

```text
├── Data/
│   ├── README.md                        # Guidelines keeping the 20% reporting set untouched
│   ├── reporting_set.csv                # Untouched 20% stratified reporting split (1,320 rows)
│   └── working_set.csv                  # 80% stratified training/working split (5,278 rows)
├── NOTEBOOKS/
│   ├── student2_ensemble_models.ipynb   # Student 2 (Person B): Random Forest & HistGradientBoosting
│   └── student3_neural_network.ipynb    # Student 3 (Person C): PyTorch neural network (MLP)
├── OUTPUT/
│   ├── .gitkeep
│   ├── student2_ensemble_cv_summary.csv # Cross-validated model comparison metrics (Student 2)
│   ├── student3_nn_cv_summary.csv       # Best neural network CV metrics, same format as Student 2 (Student 3)
│   ├── student3_nn_search_results.csv   # All neural network hyperparameter configurations tried (Student 3)
│   └── student3_nn_permutation_importance.csv # Neural network permutation importances (Student 3)
├── docs/
│   └── .gitkeep                         # Project documentation
├── src/
│   └── prepare_data.py                  # Reproducible cleaning, summary stats, and 80/20 split script
├── koi.csv                              # Raw NASA Exoplanet Archive KOI cumulative table
├── .gitignore
└── README.md
```

## Section 3: Group Member Responsibilities

| Role | Group Member | Assigned Modeling Task | Notebook |
| --- | --- | --- | --- |
| Student 1 (Person A) | Paco Herrera | Penalized Logistic Regression (Ridge/Lasso/ElasticNet) & Support Vector Machine | *(pending)* |
| Student 2 (Person B) | Sae-Jin Moon | Two Ensemble Methods: Bagging (`RandomForestClassifier`) & Boosting (`HistGradientBoostingClassifier`) | [`NOTEBOOKS/student2_ensemble_models.ipynb`](NOTEBOOKS/student2_ensemble_models.ipynb) |
| Student 3 (Person C) | David Kim | Neural Network implemented and trained in PyTorch | [`NOTEBOOKS/student3_neural_network.ipynb`](NOTEBOOKS/student3_neural_network.ipynb) |

## Reproducing the Data Split

```bash
python src/prepare_data.py
```

The script drops ID and text metadata (`rowid`, `kepid`, string columns), 5 Robovetter leakage columns (`koi_score`, `koi_fpflag_*`), 19 empty columns, 3 zero-variance columns, and any rows with missing values. That leaves `N = 6,598` complete rows and `P = 95` numeric features, which it splits 80/20 with stratification (`random_state=42`).
