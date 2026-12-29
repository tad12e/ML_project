# Titanic Survival Prediction — From-Scratch ML Experiments

Supervised learning experiments on the Kaggle Titanic dataset (`train.csv`, 891 passengers), implementing **K-Nearest Neighbors (KNN)** and a **Single-Layer Feedforward Neural Network Classifier** from scratch in NumPy/Python with a strict leakage-free 70/15/15 stratified split (`random_state=42`).

## Project Overview

The project consists of three progressive stages:

1. **Baseline Preprocessing Grid (`72` Evaluations)** — [`notebooks/Titanic_Baseline_Experiments.ipynb`](notebooks/Titanic_Baseline_Experiments.ipynb)
   - Evaluates **36 preprocessing combinations** across:
     - **Missing-value handling**: `M1` (mean/mode), `M2` (median/mode), `M3` (drop incomplete rows)
     - **Feature encoding**: `E1` (one-hot all incl. `Pclass`), `E2` (label encode all), `E3` (one-hot `Sex`/`Embarked` + ordinal `Pclass`)
     - **Feature scaling**: `S1` (Min-Max), `S2` (Z-Score), `S3` (Robust IQR), `S4` (Row-wise L2 norm)
   - All models are compared on the identical complete-case validation (`n = 105`) and held-out test (`n = 105`) populations.
   - Selected preprocessing pipelines:
     - **KNN**: `M3_E3_S2` (`502` complete-case training rows, `10` features)
     - **Single-Layer Feedforward**: `M1_E3_S3` (`623` training rows, `10` features)

2. **Extended Hyperparameter & Activation Experiments** — [`model_experiments/notebooks/Titanic_Model_Experiments.ipynb`](model_experiments/notebooks/Titanic_Model_Experiments.ipynb)
   - **KNN (`M3_E3_S2`)**: `20` configurations (`K ∈ {1, 3, 5, 7, 9, 11, 13, 15, 17, 19}` × `{euclidean, manhattan}`) evaluated via both validation-set selection and Stratified 5-Fold Cross-Validation (`100` fold evaluations).
   - **Single-Layer Feedforward (`M1_E3_S3`)**: `84` configurations (`7` activations: `Step`, `Sigmoid`, `Tanh`, `Linear`, `ReLU`, `Leaky ReLU`, `Softsign` × `4` learning rates `{0.001, 0.01, 0.1, 0.5}` × `3` epoch budgets `{100, 300, 500}`).

3. **Extended Class-Wise & Macro-F1 Evaluation** — [`model_experiments/notebooks/Titanic_Model_Experiments_Extended_Eval.ipynb`](model_experiments/notebooks/Titanic_Model_Experiments_Extended_Eval.ipynb)
   - Computes Class 0 (`Did not survive`), Class 1 (`Survived`), and Macro-averaged Precision, Recall, and F1 across all baseline, KNN, and Feedforward runs without retraining.

---

## Key Held-Out Test Results (`n = 105`)

| Model | Configuration | Accuracy | Survivor Precision (C1) | Survivor Recall (C1) | Survivor F1 (C1) | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **KNN (5-Fold CV)** | `M3_E3_S2`, `manhattan`, `K=11` | **0.7714** | **0.8056** | 0.6304 | **0.7073** | **0.7599** | **0.8095** |
| **KNN (Val-Selected)** | `M3_E3_S2`, `manhattan`, `K=3` | 0.7429 | 0.7317 | 0.6522 | 0.6897 | 0.7351 | 0.7929 |
| **Feedforward (Extended)** | `M1_E3_S3`, `Leaky ReLU`, `lr=0.1`, `ep=100` | 0.7238 | 0.6889 | **0.6739** | 0.6813 | 0.7188 | 0.7623 |
| **Feedforward (Baseline)** | `M1_E3_S3`, `Sigmoid`, `lr=0.1`, `ep=100`, `thr=0.4` | 0.6857 | 0.6182 | 0.7391 | 0.6733 | — | 0.7616 |

---

## Repository Structure

```text
├── data/                         # Titanic CSVs (train.csv, test.csv, gender_submission.csv) & split_indices.json
├── notebooks/                    # Baseline 36-combination ablation notebook
├── models/                       # Saved baseline best KNN and Feedforward weights (.npz) & configs
├── results/                      # Baseline experiment CSVs, JSONs, and logs
├── checkpoints/                  # Per-experiment checkpoint JSONs (36 preprocessing jobs)
├── visualizations/               # Baseline ablation, sensitivity, training loss, and evaluation plots
├── presentation/                 # Baseline experiment report (experiment_report.md)
└── model_experiments/            # Extended KNN (Val + 5-Fold CV) & 84-config Feedforward experiments
    ├── checkpoints/              # Checkpoints for feedforward, knn_val, and knn_cv
    ├── extended_evaluation/      # Class 0, Class 1, and Macro-F1 tables & report
    ├── models/                   # Saved best_knn_val, best_knn_cv, and best_feedforward artifacts
    ├── notebooks/                # Extended experiment notebooks
    ├── predictions/              # Validation, test, FP, and FN passenger-level CSVs
    ├── reports/                  # Full experiment report (final_model_experiments_report.md)
    ├── results/                  # 84-config FF results, loss histories, 100-fold CV metrics, error analysis
    └── visualizations/           # Loss curves, heatmaps, K-curves, test comparison, subgroup error plots
```
