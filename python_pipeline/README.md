# Titanic ML — Pure Python Pipeline (`numpy` + `pandas` only)

Clean, modular, from-scratch Python implementation with **zero `scikit-learn` or deep-learning dependencies**. Everything uses only the Python standard library, `numpy`, and `pandas`.

You can configure and tune **every** preprocessing option (`M1–M3`, `E1–E3`, `S1–S4`) and **every** model hyperparameter (KNN, 0-hidden Single-Layer Feedforward, and 1-hidden-layer MLP) instead of being stuck with a single fixed baseline.

## Folder structure

```text
python_pipeline/
├── config.py          # Paths, feature lists, valid preprocessing & model options
├── data_loader.py     # Loads data/train.csv & data/split_indices.json (+ pure NumPy stratified K-fold)
├── preprocessing.py   # M1–M3 missing, E1–E3 encoding, S1–S4 scaling (fit strictly on train)
├── metrics.py         # Accuracy, Class 1/0 P/R/F1, Macro-F1, ROC-AUC (Mann-Whitney U), CM
├── models/
│   ├── knn.py         # From-scratch KNN (manual K, Validation-set K selection, Stratified 5-Fold CV)
│   ├── feedforward.py # From-scratch 0-hidden single-layer FF (7 activations)
│   └── mlp.py         # From-scratch 1-hidden-layer MLP (configurable hidden neurons, backprop + BCE)
├── runner.py          # Single-run and full hyperparameter/preprocessing sweep runners
└── main.py            # CLI entrypoint — prints metrics & saves CSV reports to outputs/
```

## Quick examples

Run from the repository root (`ML_project/`):

```bash
# 1. Compare KNN (CV & Val), Single-Layer FF, and 3-Hidden MLP side by side
python3 python_pipeline/main.py --mode compare

# 2. Run ONE completely custom model + preprocessing combo
python3 python_pipeline/main.py --mode single --model mlp \
  --missing M1 --encoding E3 --scaling S3 \
  --hidden 4 --mlp-activation tanh --lr 0.1 --epochs 500 --threshold 0.5

# 3. Sweep all 36 preprocessing combinations using YOUR chosen model settings
python3 python_pipeline/main.py --mode sweep-preproc \
  --metric manhattan --k-method manual --k 7 \
  --ff-activation "Leaky ReLU" --mlp-activation relu --hidden 3 --lr 0.5 --epochs 300

# 4. Full KNN tuning across preprocessing, metrics, and K-selection methods (Val vs 5-Fold CV)
python3 python_pipeline/main.py --mode tune-knn \
  --missing M1 M2 M3 --encoding E1 E2 E3 --scaling S1 S2 S3 S4 \
  --metric euclidean manhattan --k-method val cv5 --k-values 1 3 5 7 9 11 13 15 17 19

# 5. Full Single-Layer Feedforward tuning (7 activations x LR x epochs x threshold)
python3 python_pipeline/main.py --mode tune-ff \
  --missing M1 --encoding E3 --scaling S3 \
  --lr 0.001 0.01 0.1 0.5 --epochs 100 300 500 --threshold 0.4 0.5 0.6

# 6. Full MLP tuning (hidden sizes x activations x LR x epochs)
python3 python_pipeline/main.py --mode tune-mlp \
  --missing M1 --encoding E3 --scaling S3 \
  --hidden 2 3 4 5 --mlp-activation tanh sigmoid relu leaky_relu \
  --lr 0.05 0.1 0.5 --epochs 300 500 1000
```

All sweep results are saved as CSV files under `python_pipeline/outputs/`.
