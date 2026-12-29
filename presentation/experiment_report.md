# Titanic Baseline Experiment Report (36 Preprocessing Combinations × 2 From-Scratch Models)

## 1. Executive Summary
- **Total Preprocessing Combinations Executed**: 36 / 36 (3 Missing-Value × 3 Encoding × 4 Scaling)
- **Total Model Evaluations Completed**: 72 / 72 (36 KNN + 36 Single-Layer Feedforward)
- **Failed Experiments**: 0
- **Primary Model Selection Metric**: Validation F1-score evaluated on the **identical complete-case validation population** (`n = 105`).

### Best Models Summary
| Model | Best Config | Hyperparameters | Train N | Val F1 (n=105) | Val Acc | Val AUC | Test F1 (n=105) | Test Acc | Test Prec | Test Rec | Test AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KNN (From Scratch)** | `M3_E3_S2` | `k=3`, `metric=manhattan` | 502 | **0.8684** | 0.9048 | 0.9118 | **0.6897** | 0.7429 | 0.7317 | 0.6522 | 0.7929 |
| **Single-Layer Feedforward** | `M1_E3_S3` | `lr=0.1`, `epochs=100`, `thr=0.4` | 623 | **0.8605** | 0.8857 | 0.9085 | **0.6733** | 0.6857 | 0.6182 | 0.7391 | 0.7616 |

> **Architecture Note**: The feedforward classifier is explicitly implemented as a **single-layer feedforward linear classifier** (a single output neuron with sigmoid activation, `z = Xw + b`, `y_hat = sigmoid(z)`), trained via binary cross-entropy loss and batch gradient descent (`seed=42`) with **no hidden layers** (not a multi-layer perceptron).

---

## 2. Dataset, Data Splitting & Fairness Protocol
- **Source**: `/content/drive/MyDrive/Titanic-ML-Project/data/train.csv` (891 rows, 12 columns).
- **Target**: `Survived` (`0` = did not survive, `1` = survived).
- **Initial Selected Features**: Numerical/ordinal (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`) and categorical (`Sex`, `Embarked`).
- **Excluded Baseline Features**: `PassengerId`, `Name`, `Ticket`, `Cabin` (reserved for post-baseline feature engineering).
- **Stratified 70/15/15 Split (`random_state=42`)**:
  - Raw Train: **623** rows (M1/M2 use all 623 rows; M3 drops rows with missing `Age`/`Embarked` leaving **502** training rows).
  - Raw Validation: **134** rows → Complete-case validation population used across **all** M1/M2/M3 experiments: **105** passengers.
  - Raw Test: **134** rows → Complete-case untouched test population used for final evaluation: **105** passengers.
- All imputation, encoding, and scaling statistics were fitted strictly on the training split.

---

## 3. Preprocessing Ablation Analysis (Validation F1)

### Missing-Value Handling (`M1` Mean/Mode, `M2` Median/Mode, `M3` Drop Incomplete Rows)
| missing_method | KNN Mean Val F1 | KNN Max Val F1 | Feedforward Mean Val F1 | Feedforward Max Val F1 |
|---|---:|---:|---:|---:|
| M1 | 0.7985 | 0.8451 | 0.7841 | 0.8605 |
| M2 | 0.8044 | 0.8533 | 0.7829 | 0.8605 |
| M3 | 0.8057 | 0.8684 | 0.7804 | 0.8571 |

### Feature Encoding (`E1` OHE All incl. Pclass, `E2` Label Encode All, `E3` OHE Sex/Embarked + Ordinal Pclass)
| encoding_method | KNN Mean Val F1 | KNN Max Val F1 | Feedforward Mean Val F1 | Feedforward Max Val F1 |
|---|---:|---:|---:|---:|
| E1 | 0.8100 | 0.8571 | 0.7834 | 0.8571 |
| E2 | 0.7939 | 0.8533 | 0.7757 | 0.8571 |
| E3 | 0.8048 | 0.8684 | 0.7883 | 0.8605 |

### Feature Scaling (`S1` Min-Max, `S2` Z-Score, `S3` Robust IQR, `S4` Row-wise L2 Norm)
| scaling_method | KNN Mean Val F1 | KNN Max Val F1 | Feedforward Mean Val F1 | Feedforward Max Val F1 |
|---|---:|---:|---:|---:|
| S1 | 0.8454 | 0.8533 | 0.7984 | 0.8293 |
| S2 | 0.8454 | 0.8684 | 0.8501 | 0.8571 |
| S3 | 0.8314 | 0.8421 | 0.8568 | 0.8605 |
| S4 | 0.6894 | 0.7250 | 0.6245 | 0.6374 |

---

## 4. Untouched Test-Set Evaluation & Confusion Matrices

### Best KNN (`M3_E3_S2`, `k=3`, `manhattan`)
- Confusion Matrix (n=105): `TP=30`, `TN=48`, `FP=11`, `FN=16`

### Best Single-Layer Feedforward (`M1_E3_S3`, `lr=0.1`, `epochs=100`, `threshold=0.4`)
- Confusion Matrix (n=105): `TP=34`, `TN=38`, `FP=21`, `FN=12`
- Auxiliary Full Test Set Evaluation (M1 imputed, n=134): Accuracy=0.7015, F1=0.6610, ROC-AUC=0.7966
- Final Training BCE Loss: `0.509795`
- Learned Bias: `-0.822918`
- Learned Feature Weights:
- `Pclass`: `-0.187693`
- `Age`: `-0.287205`
- `SibSp`: `-0.301834`
- `Parch`: `-0.045077`
- `Fare`: `0.267338`
- `Sex_female`: `0.555721`
- `Sex_male`: `-0.567464`
- `Embarked_C`: `0.003191`
- `Embarked_Q`: `-0.004941`
- `Embarked_S`: `-0.010111`

---

## 5. Complete 36-Combination Results Table (72 Baseline Evaluations)
| Exp ID | Train N | Val N | KNN Params (k, metric) | KNN Val F1 | KNN Val Acc | KNN Val AUC | FF Params (lr, ep, thr) | FF Val F1 | FF Val Acc | FF Val AUC |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| M1_E1_S1 | 623 | 105 | k=3, euclidean | 0.8378 | 0.8857 | 0.8780 | lr=0.1, ep=500, thr=0.4 | 0.7895 | 0.8476 | 0.9301 |
| M1_E1_S2 | 623 | 105 | k=3, euclidean | 0.8378 | 0.8857 | 0.8832 | lr=0.1, ep=500, thr=0.4 | 0.8537 | 0.8857 | 0.9297 |
| M1_E1_S3 | 623 | 105 | k=3, euclidean | 0.8267 | 0.8762 | 0.8729 | lr=0.1, ep=100, thr=0.4 | 0.8571 | 0.8857 | 0.9065 |
| M1_E1_S4 | 623 | 105 | k=7, euclidean | 0.7250 | 0.7905 | 0.8407 | lr=0.01, ep=300, thr=0.4 | 0.6250 | 0.6571 | 0.7105 |
| M1_E2_S1 | 623 | 105 | k=3, euclidean | 0.8378 | 0.8857 | 0.8780 | lr=0.01, ep=500, thr=0.4 | 0.7812 | 0.8667 | 0.9226 |
| M1_E2_S2 | 623 | 105 | k=3, manhattan | 0.8158 | 0.8667 | 0.8812 | lr=0.1, ep=500, thr=0.4 | 0.8395 | 0.8762 | 0.9313 |
| M1_E2_S3 | 623 | 105 | k=11, manhattan | 0.8312 | 0.8762 | 0.8979 | lr=0.1, ep=300, thr=0.4 | 0.8571 | 0.8857 | 0.9183 |
| M1_E2_S4 | 623 | 105 | k=5, manhattan | 0.6753 | 0.7619 | 0.8026 | lr=0.01, ep=300, thr=0.4 | 0.6250 | 0.6571 | 0.7125 |
| M1_E3_S1 | 623 | 105 | k=3, euclidean | 0.8378 | 0.8857 | 0.8780 | lr=0.1, ep=500, thr=0.3 | 0.8293 | 0.8667 | 0.9277 |
| M1_E3_S2 | 623 | 105 | k=11, manhattan | 0.8451 | 0.8952 | 0.9342 | lr=0.1, ep=500, thr=0.4 | 0.8537 | 0.8857 | 0.9297 |
| M1_E3_S3 | 623 | 105 | k=11, euclidean | 0.8158 | 0.8667 | 0.9218 | lr=0.1, ep=100, thr=0.4 | 0.8605 | 0.8857 | 0.9085 |
| M1_E3_S4 | 623 | 105 | k=3, euclidean | 0.6957 | 0.8000 | 0.7887 | lr=0.01, ep=300, thr=0.4 | 0.6374 | 0.6857 | 0.7090 |
| M2_E1_S1 | 623 | 105 | k=3, euclidean | 0.8533 | 0.8952 | 0.8833 | lr=0.1, ep=500, thr=0.4 | 0.7895 | 0.8476 | 0.9301 |
| M2_E1_S2 | 623 | 105 | k=3, manhattan | 0.8533 | 0.8952 | 0.8839 | lr=0.1, ep=500, thr=0.4 | 0.8537 | 0.8857 | 0.9309 |
| M2_E1_S3 | 623 | 105 | k=3, euclidean | 0.8421 | 0.8857 | 0.8767 | lr=0.1, ep=100, thr=0.4 | 0.8571 | 0.8857 | 0.9057 |
| M2_E1_S4 | 623 | 105 | k=3, manhattan | 0.6957 | 0.8000 | 0.8225 | lr=0.01, ep=300, thr=0.4 | 0.6250 | 0.6571 | 0.7105 |
| M2_E2_S1 | 623 | 105 | k=3, euclidean | 0.8533 | 0.8952 | 0.8833 | lr=0.01, ep=500, thr=0.4 | 0.7812 | 0.8667 | 0.9226 |
| M2_E2_S2 | 623 | 105 | k=3, manhattan | 0.8312 | 0.8762 | 0.8847 | lr=0.1, ep=500, thr=0.4 | 0.8395 | 0.8762 | 0.9309 |
| M2_E2_S3 | 623 | 105 | k=11, manhattan | 0.8312 | 0.8762 | 0.8985 | lr=0.1, ep=300, thr=0.4 | 0.8571 | 0.8857 | 0.9179 |
| M2_E2_S4 | 623 | 105 | k=3, manhattan | 0.6571 | 0.7714 | 0.8044 | lr=0.01, ep=300, thr=0.4 | 0.6250 | 0.6571 | 0.7125 |
| M2_E3_S1 | 623 | 105 | k=3, euclidean | 0.8533 | 0.8952 | 0.8833 | lr=0.1, ep=500, thr=0.3 | 0.8293 | 0.8667 | 0.9281 |
| M2_E3_S2 | 623 | 105 | k=3, manhattan | 0.8533 | 0.8952 | 0.8957 | lr=0.1, ep=500, thr=0.4 | 0.8395 | 0.8762 | 0.9293 |
| M2_E3_S3 | 623 | 105 | k=3, euclidean | 0.8267 | 0.8762 | 0.8820 | lr=0.1, ep=100, thr=0.4 | 0.8605 | 0.8857 | 0.9077 |
| M2_E3_S4 | 623 | 105 | k=3, manhattan | 0.7027 | 0.7905 | 0.8140 | lr=0.01, ep=300, thr=0.4 | 0.6374 | 0.6857 | 0.7090 |
| M3_E1_S1 | 502 | 105 | k=11, euclidean | 0.8451 | 0.8952 | 0.9372 | lr=0.1, ep=500, thr=0.4 | 0.8250 | 0.8667 | 0.9321 |
| M3_E1_S2 | 502 | 105 | k=3, manhattan | 0.8571 | 0.8952 | 0.8981 | lr=0.1, ep=500, thr=0.4 | 0.8571 | 0.8857 | 0.9336 |
| M3_E1_S3 | 502 | 105 | k=3, euclidean | 0.8354 | 0.8762 | 0.8798 | lr=0.1, ep=100, thr=0.4 | 0.8471 | 0.8762 | 0.9057 |
| M3_E1_S4 | 502 | 105 | k=5, euclidean | 0.7105 | 0.7905 | 0.7950 | lr=0.01, ep=500, thr=0.4 | 0.6207 | 0.6857 | 0.7109 |
| M3_E2_S1 | 502 | 105 | k=11, euclidean | 0.8451 | 0.8952 | 0.9372 | lr=0.01, ep=500, thr=0.4 | 0.7671 | 0.8381 | 0.9273 |
| M3_E2_S2 | 502 | 105 | k=3, manhattan | 0.8462 | 0.8857 | 0.9002 | lr=0.1, ep=500, thr=0.4 | 0.8571 | 0.8857 | 0.9324 |
| M3_E2_S3 | 502 | 105 | k=3, euclidean | 0.8354 | 0.8762 | 0.8920 | lr=0.1, ep=300, thr=0.4 | 0.8571 | 0.8857 | 0.9171 |
| M3_E2_S4 | 502 | 105 | k=7, euclidean | 0.6667 | 0.7429 | 0.7749 | lr=0.01, ep=500, thr=0.4 | 0.6207 | 0.6857 | 0.7117 |
| M3_E3_S1 | 502 | 105 | k=11, euclidean | 0.8451 | 0.8952 | 0.9385 | lr=0.1, ep=500, thr=0.7 | 0.7937 | 0.8762 | 0.9321 |
| M3_E3_S2 | 502 | 105 | k=3, manhattan | 0.8684 | 0.9048 | 0.9118 | lr=0.1, ep=500, thr=0.4 | 0.8571 | 0.8857 | 0.9340 |
| M3_E3_S3 | 502 | 105 | k=11, manhattan | 0.8378 | 0.8857 | 0.9346 | lr=0.1, ep=500, thr=0.4 | 0.8571 | 0.8857 | 0.9269 |
| M3_E3_S4 | 502 | 105 | k=3, manhattan | 0.6757 | 0.7714 | 0.8046 | lr=0.01, ep=500, thr=0.4 | 0.6047 | 0.6762 | 0.7105 |

---

## 6. Saved Visualizations & Project Artifacts
- `visualizations/knn_vs_feedforward_f1_heatmap.png`
- `visualizations/preprocessing_ablation_comparison.png`
- `visualizations/hyperparameter_sensitivity.png`
- `visualizations/best_feedforward_training_loss.png`
- `visualizations/best_models_test_evaluation.png`
- `models/best_knn/` (`best_knn_config.json`, `best_knn_model.npz`, `preprocessing_params.json`)
- `models/best_feedforward/` (`best_feedforward_config.json`, `best_feedforward_model.npz`, `preprocessing_params.json`)
- `results/` (`baseline_summary_36_combos.csv`, `baseline_summary_72_evals.csv`, `knn_all_hyperparam_results.csv`, `feedforward_all_hyperparam_results.csv`, `best_models_final_evaluation.json`, `experiment_logs.jsonl`, `failed_experiments.json`)
- `checkpoints/` (`checkpoint_manifest.json`, `split_indices.json`, `jobs/*.json`)

## 7. Next Steps
Investigate feature engineering using the excluded columns (`Name` titles, `Ticket` group sizes/prefixes, `Cabin` deck/presence) and re-evaluate against these baseline benchmarks.
