# Titanic Supervised Learning — Remaining Model Experiments Report

## 1. Confirmed Experimental Setup & Selected Preprocessing
All existing stratified splits (`random_state=42`, 70% train / 15% val / 15% test on `Survived`) and previously selected preprocessing configurations were preserved without re-running the 36-combination preprocessing grid:

- **Selected KNN Preprocessing (`M3_E3_S2`)**:
  - `M3`: Drop rows with missing values in the 7 selected features (`train: 623 → 502`, `val: 134 → 105`, `test: 134 → 105`).
  - `E3`: One-hot encode `Sex` and `Embarked`; preserve `Pclass` as ordinal (`10` features total).
  - `S2`: Z-score standardization fitted strictly on training data.
- **Selected Single-Layer Feedforward Preprocessing (`M1_E3_S3`)**:
  - `M1`: Mean imputation for numerical features (`Age ≈ 30.05`, `Fare ≈ 30.87`) and mode imputation for categorical features (`Sex = male`, `Embarked = S`), fitted strictly on training data (`train: 623`, `val: 105`, `test: 105`).
  - `E3`: One-hot encode `Sex` and `Embarked`; preserve `Pclass` as ordinal (`10` features total).
  - `S3`: Robust scaling (`(X - median) / IQR`, with `scale = 1.0` where `IQR = 0`) fitted strictly on training data.

---

## 2. Phase 1 — KNN Experiments (`M3_E3_S2`)

### Design Choices
- **Candidate K values (`1, 3, 5, 7, 9, 11, 13, 15, 17, 19`)**: These are our selected experimental candidates (not prescribed by the PowerPoint) to span very local (`K=1`), small (`3, 5`), medium (`7, 9, 11`), and smooth (`13–19`) neighborhoods. All values satisfy `K <= 401` (smallest CV training fold) and `K <= 502` (full M3 training set). Odd K reduces tie frequency in binary classification, while any tie is resolved deterministically by the **closest neighbor's class**.
- **Distance measures (`euclidean` vs. `manhattan`)**: Tested on the exact same observations to compare L2 geometric distance vs. L1 coordinate-wise distance across mixed ordinal/binary/continuous features.
- **Stratified 5-Fold Cross-Validation**: Splits only the `502` M3 training rows into 5 stratified folds (`random_state=42`). Within each fold, `E3` and `S2` scaling parameters are fitted strictly on that fold's training split (`~401` rows) before transforming the held-out fold (`~100–101` rows), preventing data leakage.

### Method 1: Validation-Set Results (20 Configurations, `n = 105`)
| Config ID | Distance | K | Accuracy | Precision | Recall | F1 | ROC-AUC | CM [[TN, FP], [FN, TP]] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| KNN_VAL_euclidean_K01 | euclidean | 1 | 0.7714 | 0.6667 | 0.7368 | 0.7000 | 0.7639 | [[53, 14], [10, 28]] |
| KNN_VAL_euclidean_K03 | euclidean | 3 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8720 | [[60, 7], [8, 30]] |
| KNN_VAL_euclidean_K05 | euclidean | 5 | 0.8762 | 0.8378 | 0.8158 | 0.8267 | 0.9089 | [[61, 6], [7, 31]] |
| KNN_VAL_euclidean_K07 | euclidean | 7 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.9234 | [[60, 7], [8, 30]] |
| KNN_VAL_euclidean_K09 | euclidean | 9 | 0.8762 | 0.8788 | 0.7632 | 0.8169 | 0.9277 | [[63, 4], [9, 29]] |
| KNN_VAL_euclidean_K11 | euclidean | 11 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.9360 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K13 | euclidean | 13 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.9350 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K15 | euclidean | 15 | 0.9048 | 0.9375 | 0.7895 | 0.8571 | 0.9281 | [[65, 2], [8, 30]] |
| KNN_VAL_euclidean_K17 | euclidean | 17 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.9354 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K19 | euclidean | 19 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.9291 | [[63, 4], [11, 27]] |
| KNN_VAL_manhattan_K01 | manhattan | 1 | 0.7810 | 0.6829 | 0.7368 | 0.7089 | 0.7714 | [[54, 13], [10, 28]] |
| KNN_VAL_manhattan_K03 | manhattan | 3 | 0.9048 | 0.8684 | 0.8684 | 0.8684 | 0.9118 | [[62, 5], [5, 33]] |
| KNN_VAL_manhattan_K05 | manhattan | 5 | 0.8762 | 0.8571 | 0.7895 | 0.8219 | 0.9163 | [[62, 5], [8, 30]] |
| KNN_VAL_manhattan_K07 | manhattan | 7 | 0.8857 | 0.8611 | 0.8158 | 0.8378 | 0.9242 | [[62, 5], [7, 31]] |
| KNN_VAL_manhattan_K09 | manhattan | 9 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.9409 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K11 | manhattan | 11 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.9419 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K13 | manhattan | 13 | 0.8762 | 0.9032 | 0.7368 | 0.8116 | 0.9409 | [[64, 3], [10, 28]] |
| KNN_VAL_manhattan_K15 | manhattan | 15 | 0.8857 | 0.9333 | 0.7368 | 0.8235 | 0.9315 | [[65, 2], [10, 28]] |
| KNN_VAL_manhattan_K17 | manhattan | 17 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.9332 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K19 | manhattan | 19 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.9260 | [[64, 3], [9, 29]] |

### Method 2: Stratified 5-Fold Cross-Validation Summary (20 Configurations × 5 Folds = 100 Evals)
| Config ID | Distance | K | Mean Acc ± SD | Mean Prec ± SD | Mean Rec ± SD | Mean F1 ± SD | Mean AUC ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| KNN_CV5_euclidean_K01 | euclidean | 1 | 0.7431 ± 0.0439 | 0.6978 ± 0.0715 | 0.6624 ± 0.0849 | 0.6761 ± 0.0537 | 0.7306 ± 0.0459 |
| KNN_CV5_euclidean_K03 | euclidean | 3 | 0.7849 ± 0.0436 | 0.7593 ± 0.0252 | 0.6872 ± 0.1097 | 0.7190 ± 0.0668 | 0.8099 ± 0.0445 |
| KNN_CV5_euclidean_K05 | euclidean | 5 | 0.7909 ± 0.0568 | 0.7853 ± 0.0612 | 0.6677 ± 0.1308 | 0.7177 ± 0.0888 | 0.8316 ± 0.0504 |
| KNN_CV5_euclidean_K07 | euclidean | 7 | 0.7830 ± 0.0565 | 0.7667 ± 0.0593 | 0.6677 ± 0.1262 | 0.7106 ± 0.0858 | 0.8404 ± 0.0551 |
| KNN_CV5_euclidean_K09 | euclidean | 9 | 0.7989 ± 0.0622 | 0.7893 ± 0.0646 | 0.6873 ± 0.1297 | 0.7317 ± 0.0904 | 0.8495 ± 0.0580 |
| KNN_CV5_euclidean_K11 | euclidean | 11 | 0.7929 ± 0.0428 | 0.7797 ± 0.0408 | 0.6820 ± 0.0827 | 0.7266 ± 0.0624 | 0.8509 ± 0.0593 |
| KNN_CV5_euclidean_K13 | euclidean | 13 | 0.7969 ± 0.0427 | 0.7994 ± 0.0239 | 0.6676 ± 0.1150 | 0.7239 ± 0.0708 | 0.8473 ± 0.0540 |
| KNN_CV5_euclidean_K15 | euclidean | 15 | 0.8029 ± 0.0409 | 0.8175 ± 0.0252 | 0.6626 ± 0.1052 | 0.7289 ± 0.0677 | 0.8481 ± 0.0536 |
| KNN_CV5_euclidean_K17 | euclidean | 17 | 0.7929 ± 0.0459 | 0.8037 ± 0.0296 | 0.6479 ± 0.1161 | 0.7139 ± 0.0764 | 0.8482 ± 0.0556 |
| KNN_CV5_euclidean_K19 | euclidean | 19 | 0.7909 ± 0.0453 | 0.7962 ± 0.0321 | 0.6529 ± 0.1197 | 0.7134 ± 0.0742 | 0.8457 ± 0.0586 |
| KNN_CV5_manhattan_K01 | manhattan | 1 | 0.7450 ± 0.0452 | 0.6992 ± 0.0721 | 0.6673 ± 0.0871 | 0.6793 ± 0.0559 | 0.7330 ± 0.0475 |
| KNN_CV5_manhattan_K03 | manhattan | 3 | 0.7869 ± 0.0371 | 0.7610 ± 0.0289 | 0.6918 ± 0.0838 | 0.7235 ± 0.0554 | 0.8092 ± 0.0375 |
| KNN_CV5_manhattan_K05 | manhattan | 5 | 0.7849 ± 0.0485 | 0.7751 ± 0.0518 | 0.6626 ± 0.1094 | 0.7116 ± 0.0758 | 0.8270 ± 0.0433 |
| KNN_CV5_manhattan_K07 | manhattan | 7 | 0.7829 ± 0.0417 | 0.7806 ± 0.0677 | 0.6527 ± 0.0963 | 0.7075 ± 0.0650 | 0.8396 ± 0.0505 |
| KNN_CV5_manhattan_K09 | manhattan | 9 | 0.7989 ± 0.0539 | 0.7876 ± 0.0617 | 0.6921 ± 0.1165 | 0.7337 ± 0.0792 | 0.8489 ± 0.0532 |
| KNN_CV5_manhattan_K11 | manhattan | 11 | 0.8029 ± 0.0391 | 0.7963 ± 0.0324 | 0.6920 ± 0.1015 | 0.7378 ± 0.0622 | 0.8479 ± 0.0565 |
| KNN_CV5_manhattan_K13 | manhattan | 13 | 0.8048 ± 0.0290 | 0.8106 ± 0.0435 | 0.6820 ± 0.0845 | 0.7378 ± 0.0487 | 0.8467 ± 0.0587 |
| KNN_CV5_manhattan_K15 | manhattan | 15 | 0.8029 ± 0.0387 | 0.8139 ± 0.0385 | 0.6673 ± 0.0871 | 0.7315 ± 0.0606 | 0.8513 ± 0.0547 |
| KNN_CV5_manhattan_K17 | manhattan | 17 | 0.8009 ± 0.0408 | 0.8175 ± 0.0321 | 0.6577 ± 0.1167 | 0.7246 ± 0.0719 | 0.8458 ± 0.0599 |
| KNN_CV5_manhattan_K19 | manhattan | 19 | 0.7969 ± 0.0358 | 0.8079 ± 0.0367 | 0.6576 ± 0.0957 | 0.7221 ± 0.0603 | 0.8437 ± 0.0634 |

*(Per-fold metrics and confusion matrices for all 100 fold evaluations are saved in `results/knn_cv_100_fold_evals.csv`.)*

### K-Selection Method Comparison (Selected Without Test Data)
| Selection Method | Winner Config | Distance | K | Selection F1 | Selection Acc | Selection Prec | Selection Rec | Selection ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Validation-Set (`n=105`) | `KNN_VAL_manhattan_K03` | manhattan | 3 | **0.8684** | 0.9048 | 0.8684 | 0.8684 | 0.9118 |
| Stratified 5-Fold CV (`n=502`) | `KNN_CV5_manhattan_K11` | manhattan | 11 | **0.7378** | 0.8029 | 0.7963 | 0.6920 | 0.8479 |

- **Why they differ**: Both methods select **Manhattan** distance, showing L1 distance handles the mix of standardized continuous (`Age`, `Fare`) and binary one-hot (`Sex`, `Embarked`) features more effectively than L2 Euclidean distance. However, single-split validation (`n=105`) peaks at **`K=3`** (`F1 = 0.8684`), whereas 5-fold CV across all `502` training passengers favors **`K=11`** (`mean F1 = 0.7378 ± 0.0622` vs. `K=3` `0.7235 ± 0.0554`). A single 105-row validation split has higher variance and rewards a sharper local neighborhood (`K=3`), while averaging across 5 folds favors smoother voting (`K=11`) that reduces sensitivity to local noise.

---

## 3. Phase 2 — Single-Layer Feedforward Classifier (`M1_E3_S3`)

Architecture: `Features → Weighted Sum + Bias (z = Xw + b) → Activation → Class Prediction` (single output unit, no hidden layers, `seed=42`).

### Activation Functions, Thresholds & Training Objectives
Starting with **Step, Sigmoid, and Tanh** (as recommended by PowerPoint pages 7–8), followed by **Linear, ReLU, Leaky ReLU, and Softsign**:

| Activation | Formula | Range | Decision Rule | Output Type | Loss & Training Rule | ROC-AUC Valid |
|---|---|---|---|---|---|---|
| Step | `f(z) = 1 if z >= 0 else 0` | `{0, 1}` | `z < 0 -> 0; z >= 0 -> 1` | discrete_binary | Perceptron 0-1 Mistake Rate (Perceptron Learning Rule) | No |
| Sigmoid | `f(z) = 1 / (1 + exp(-z))` | `(0, 1)` | `probability >= 0.5 -> 1` | probability | Binary Cross-Entropy (BCE) | Yes |
| Tanh | `f(z) = tanh(z)` | `(-1, 1)` | `output >= 0 -> 1` | continuous_score | MSE on signed targets {-1, +1} | Yes |
| Linear | `f(z) = z` | `(-inf, +inf)` | `output >= 0 -> 1` | unbounded_score | MSE on signed targets {-1, +1} | Yes |
| ReLU | `f(z) = max(0, z)` | `[0, +inf)` | `output > 0 -> 1; else 0` | nonnegative_score | MSE on targets {0, 1} | Yes |
| Leaky ReLU | `f(z) = z if z >= 0 else 0.01*z` | `(-inf, +inf)` | `output >= 0 -> 1` | unbounded_score | MSE on signed targets {-1, +1} | Yes |
| Softsign | `f(z) = z / (1 + |z|)` | `(-1, 1)` | `output >= 0 -> 1` | continuous_score | MSE on signed targets {-1, +1} | Yes |

- **Mathematical & Loss Justification**:
  - **Step** is non-differentiable (`f'(z) = 0` almost everywhere, undefined at `0`), so standard backpropagation/gradient descent cannot be applied directly. We train it using the **batch Perceptron learning rule** (`w ← w + lr · mean((y - y_hat) · X)`, `b ← b + lr · mean(y - y_hat)`). Its `(0, 1)` discrete output cannot be treated as a calibrated probability, so ROC-AUC is reported as `N/A`.
  - **Sigmoid** outputs probabilities in `(0, 1)`, paired naturally with **Binary Cross-Entropy (BCE)** and threshold `≥ 0.5`.
  - **Tanh** (`(-1, 1)`), **Softsign** (`(-1, 1)`), **Linear** (`(-∞, +∞)`), and **Leaky ReLU** (`(-∞, +∞)`) use threshold `output ≥ 0 → class 1`. Training with **MSE against signed targets `y ∈ (-1, 1)`** centers `0` as the symmetric midpoint between both classes and yields continuous scores suitable for ROC-AUC ranking.
  - **ReLU** outputs in `[0, +∞)` with threshold `output > 0 → class 1`, paired with **MSE against `(0, 1)`** targets.

### Complete 84-Configuration Results (`7 Activations × 4 LRs × 3 Epochs`)
| Config ID | Activation | LR | Epochs | Final Loss | Val Acc | Val Prec | Val Rec | Val F1 | Val AUC | CM [[TN,FP],[FN,TP]] | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| FF_step_LR0.001_EP100 | Step | 0.001 | 100 | 0.2087 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | N/A | [[60, 7], [7, 31]] | decreasing_not_converged |
| FF_step_LR0.001_EP300 | Step | 0.001 | 300 | 0.4061 | 0.8286 | 0.7941 | 0.7105 | 0.7500 | N/A | [[60, 7], [11, 27]] | oscillating_or_unstable |
| FF_step_LR0.001_EP500 | Step | 0.001 | 500 | 0.1958 | 0.8571 | 0.7347 | 0.9474 | 0.8276 | N/A | [[54, 13], [2, 36]] | oscillating_or_unstable |
| FF_step_LR0.01_EP100 | Step | 0.01 | 100 | 0.3162 | 0.7333 | 0.8125 | 0.3421 | 0.4815 | N/A | [[64, 3], [25, 13]] | oscillating_or_unstable |
| FF_step_LR0.01_EP300 | Step | 0.01 | 300 | 0.1974 | 0.8762 | 0.7778 | 0.9211 | 0.8434 | N/A | [[57, 10], [3, 35]] | oscillating_or_unstable |
| FF_step_LR0.01_EP500 | Step | 0.01 | 500 | 0.4077 | 0.7905 | 0.8077 | 0.5526 | 0.6563 | N/A | [[62, 5], [17, 21]] | oscillating_or_unstable |
| FF_step_LR0.1_EP100 | Step | 0.1 | 100 | 0.1974 | 0.7810 | 0.6316 | 0.9474 | 0.7579 | N/A | [[46, 21], [2, 36]] | oscillating_or_unstable |
| FF_step_LR0.1_EP300 | Step | 0.1 | 300 | 0.1974 | 0.8190 | 0.8065 | 0.6579 | 0.7246 | N/A | [[61, 6], [13, 25]] | oscillating_or_unstable |
| FF_step_LR0.1_EP500 | Step | 0.1 | 500 | 0.3242 | 0.6000 | 0.4744 | 0.9737 | 0.6379 | N/A | [[26, 41], [1, 37]] | oscillating_or_unstable |
| FF_step_LR0.5_EP100 | Step | 0.5 | 100 | 0.1926 | 0.8571 | 0.7447 | 0.9211 | 0.8235 | N/A | [[55, 12], [3, 35]] | oscillating_or_unstable |
| FF_step_LR0.5_EP300 | Step | 0.5 | 300 | 0.4575 | 0.8286 | 0.7632 | 0.7632 | 0.7632 | N/A | [[58, 9], [9, 29]] | oscillating_or_unstable |
| FF_step_LR0.5_EP500 | Step | 0.5 | 500 | 0.2745 | 0.8095 | 0.6607 | 0.9737 | 0.7872 | N/A | [[48, 19], [1, 37]] | oscillating_or_unstable |
| FF_sigmoid_LR0.001_EP100 | Sigmoid | 0.001 | 100 | 0.6905 | 0.5810 | 0.4375 | 0.5526 | 0.4884 | 0.5990 | [[40, 27], [17, 21]] | decreasing_not_converged |
| FF_sigmoid_LR0.001_EP300 | Sigmoid | 0.001 | 300 | 0.6771 | 0.7810 | 0.6415 | 0.8947 | 0.7473 | 0.8429 | [[48, 19], [4, 34]] | decreasing_not_converged |
| FF_sigmoid_LR0.001_EP500 | Sigmoid | 0.001 | 500 | 0.6665 | 0.8190 | 0.7021 | 0.8684 | 0.7765 | 0.8716 | [[53, 14], [5, 33]] | converged |
| FF_sigmoid_LR0.01_EP100 | Sigmoid | 0.01 | 100 | 0.6458 | 0.8381 | 0.7561 | 0.8158 | 0.7848 | 0.8892 | [[57, 10], [7, 31]] | decreasing_not_converged |
| FF_sigmoid_LR0.01_EP300 | Sigmoid | 0.01 | 300 | 0.5914 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8975 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_sigmoid_LR0.01_EP500 | Sigmoid | 0.01 | 500 | 0.5575 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.9042 | [[59, 8], [11, 27]] | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP100 | Sigmoid | 0.1 | 100 | 0.5098 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.9085 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP300 | Sigmoid | 0.1 | 300 | 0.4543 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9199 | [[60, 7], [7, 31]] | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP500 | Sigmoid | 0.1 | 500 | 0.4427 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.9273 | [[60, 7], [8, 30]] | converged |
| FF_sigmoid_LR0.5_EP100 | Sigmoid | 0.5 | 100 | 0.4427 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.9273 | [[60, 7], [8, 30]] | decreasing_not_converged |
| FF_sigmoid_LR0.5_EP300 | Sigmoid | 0.5 | 300 | 0.4366 | 0.8762 | 0.8378 | 0.8158 | 0.8267 | 0.9305 | [[61, 6], [7, 31]] | converged |
| FF_sigmoid_LR0.5_EP500 | Sigmoid | 0.5 | 500 | 0.4365 | 0.8857 | 0.8611 | 0.8158 | 0.8378 | 0.9305 | [[62, 5], [7, 31]] | converged |
| FF_tanh_LR0.001_EP100 | Tanh | 0.001 | 100 | 0.9265 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8716 | [[54, 13], [6, 32]] | decreasing_not_converged |
| FF_tanh_LR0.001_EP300 | Tanh | 0.001 | 300 | 0.8310 | 0.8476 | 0.8056 | 0.7632 | 0.7838 | 0.8951 | [[60, 7], [9, 29]] | decreasing_not_converged |
| FF_tanh_LR0.001_EP500 | Tanh | 0.001 | 500 | 0.7718 | 0.8286 | 0.7941 | 0.7105 | 0.7500 | 0.8987 | [[60, 7], [11, 27]] | decreasing_not_converged |
| FF_tanh_LR0.01_EP100 | Tanh | 0.01 | 100 | 0.6908 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.9030 | [[59, 8], [11, 27]] | decreasing_not_converged |
| FF_tanh_LR0.01_EP300 | Tanh | 0.01 | 300 | 0.6014 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.9097 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_tanh_LR0.01_EP500 | Tanh | 0.01 | 500 | 0.5805 | 0.8381 | 0.8000 | 0.7368 | 0.7671 | 0.9144 | [[60, 7], [10, 28]] | decreasing_not_converged |
| FF_tanh_LR0.1_EP100 | Tanh | 0.1 | 100 | 0.5611 | 0.8571 | 0.8286 | 0.7632 | 0.7945 | 0.9317 | [[61, 6], [9, 29]] | decreasing_not_converged |
| FF_tanh_LR0.1_EP300 | Tanh | 0.1 | 300 | 0.5525 | 0.8762 | 0.8788 | 0.7632 | 0.8169 | 0.9356 | [[63, 4], [9, 29]] | converged |
| FF_tanh_LR0.1_EP500 | Tanh | 0.1 | 500 | 0.5519 | 0.8952 | 0.8857 | 0.8158 | 0.8493 | 0.9360 | [[63, 4], [7, 31]] | converged |
| FF_tanh_LR0.5_EP100 | Tanh | 0.5 | 100 | 0.5562 | 0.8571 | 0.7949 | 0.8158 | 0.8052 | 0.9266 | [[59, 8], [7, 31]] | oscillating_or_unstable |
| FF_tanh_LR0.5_EP300 | Tanh | 0.5 | 300 | 0.5563 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9266 | [[60, 7], [7, 31]] | oscillating_or_unstable |
| FF_tanh_LR0.5_EP500 | Tanh | 0.5 | 500 | 0.5563 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9266 | [[60, 7], [7, 31]] | oscillating_or_unstable |
| FF_linear_LR0.001_EP100 | Linear | 0.001 | 100 | 0.9255 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8712 | [[54, 13], [6, 32]] | decreasing_not_converged |
| FF_linear_LR0.001_EP300 | Linear | 0.001 | 300 | 0.8319 | 0.8381 | 0.8000 | 0.7368 | 0.7671 | 0.8983 | [[60, 7], [10, 28]] | decreasing_not_converged |
| FF_linear_LR0.001_EP500 | Linear | 0.001 | 500 | 0.7712 | 0.8381 | 0.8182 | 0.7105 | 0.7606 | 0.9038 | [[61, 6], [11, 27]] | decreasing_not_converged |
| FF_linear_LR0.01_EP100 | Linear | 0.01 | 100 | 0.6806 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.9108 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_linear_LR0.01_EP300 | Linear | 0.01 | 300 | 0.5790 | 0.8476 | 0.7895 | 0.7895 | 0.7895 | 0.9266 | [[59, 8], [8, 30]] | decreasing_not_converged |
| FF_linear_LR0.01_EP500 | Linear | 0.01 | 500 | 0.5661 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.9254 | [[60, 7], [8, 30]] | converged |
| FF_linear_LR0.1_EP100 | Linear | 0.1 | 100 | 0.5635 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9262 | [[60, 7], [7, 31]] | converged |
| FF_linear_LR0.1_EP300 | Linear | 0.1 | 300 | 0.5633 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9250 | [[60, 7], [7, 31]] | converged |
| FF_linear_LR0.1_EP500 | Linear | 0.1 | 500 | 0.5633 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.9250 | [[60, 7], [7, 31]] | converged |
| FF_linear_LR0.5_EP100 | Linear | 0.5 | 100 | NaN | 0.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | [[0, 0], [0, 0]] | diverged_overflow |
| FF_linear_LR0.5_EP300 | Linear | 0.5 | 300 | NaN | 0.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | [[0, 0], [0, 0]] | diverged_overflow |
| FF_linear_LR0.5_EP500 | Linear | 0.5 | 500 | NaN | 0.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | [[0, 0], [0, 0]] | diverged_overflow |
| FF_relu_LR0.001_EP100 | ReLU | 0.001 | 100 | 0.2582 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.7891 | [[0, 67], [0, 38]] | collapsed_single_class |
| FF_relu_LR0.001_EP300 | ReLU | 0.001 | 300 | 0.1832 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.8421 | [[0, 67], [0, 38]] | collapsed_single_class |
| FF_relu_LR0.001_EP500 | ReLU | 0.001 | 500 | 0.1654 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.8786 | [[0, 67], [0, 38]] | collapsed_single_class |
| FF_relu_LR0.01_EP100 | ReLU | 0.01 | 100 | 0.1500 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.9112 | [[0, 67], [0, 38]] | collapsed_single_class |
| FF_relu_LR0.01_EP300 | ReLU | 0.01 | 300 | 0.1410 | 0.3905 | 0.3725 | 1.0000 | 0.5429 | 0.9301 | [[3, 64], [0, 38]] | converged |
| FF_relu_LR0.01_EP500 | ReLU | 0.01 | 500 | 0.1404 | 0.4095 | 0.3800 | 1.0000 | 0.5507 | 0.9277 | [[5, 62], [0, 38]] | converged |
| FF_relu_LR0.1_EP100 | ReLU | 0.1 | 100 | 0.1402 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.9269 | [[7, 60], [0, 38]] | converged |
| FF_relu_LR0.1_EP300 | ReLU | 0.1 | 300 | 0.1402 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.9277 | [[7, 60], [0, 38]] | converged |
| FF_relu_LR0.1_EP500 | ReLU | 0.1 | 500 | 0.1402 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.9277 | [[7, 60], [0, 38]] | converged |
| FF_relu_LR0.5_EP100 | ReLU | 0.5 | 100 | 0.2009 | 0.6857 | 0.5424 | 0.8421 | 0.6598 | 0.8433 | [[40, 27], [6, 32]] | decreasing_not_converged |
| FF_relu_LR0.5_EP300 | ReLU | 0.5 | 300 | 0.2709 | 0.7048 | 0.6000 | 0.5526 | 0.5753 | 0.6958 | [[53, 14], [17, 21]] | decreasing_not_converged |
| FF_relu_LR0.5_EP500 | ReLU | 0.5 | 500 | 0.1530 | 0.8095 | 0.6667 | 0.9474 | 0.7826 | 0.9191 | [[49, 18], [2, 36]] | decreasing_not_converged |
| FF_leaky_relu_LR0.001_EP100 | Leaky ReLU | 0.001 | 100 | 0.9997 | 0.5714 | 0.2308 | 0.0789 | 0.1176 | 0.2502 | [[57, 10], [35, 3]] | converged |
| FF_leaky_relu_LR0.001_EP300 | Leaky ReLU | 0.001 | 300 | 0.9811 | 0.6952 | 0.5441 | 0.9737 | 0.6981 | 0.8566 | [[36, 31], [1, 37]] | decreasing_not_converged |
| FF_leaky_relu_LR0.001_EP500 | Leaky ReLU | 0.001 | 500 | 0.9336 | 0.6857 | 0.5362 | 0.9737 | 0.6916 | 0.8943 | [[35, 32], [1, 37]] | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP100 | Leaky ReLU | 0.01 | 100 | 0.9063 | 0.7524 | 0.5968 | 0.9737 | 0.7400 | 0.9042 | [[42, 25], [1, 37]] | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP300 | Leaky ReLU | 0.01 | 300 | 0.8776 | 0.8667 | 0.7609 | 0.9211 | 0.8333 | 0.9246 | [[56, 11], [3, 35]] | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP500 | Leaky ReLU | 0.01 | 500 | 0.8660 | 0.8667 | 0.7727 | 0.8947 | 0.8293 | 0.9262 | [[57, 10], [4, 34]] | converged |
| FF_leaky_relu_LR0.1_EP100 | Leaky ReLU | 0.1 | 100 | 0.8574 | 0.9048 | 0.8500 | 0.8947 | 0.8718 | 0.9328 | [[61, 6], [4, 34]] | decreasing_not_converged |
| FF_leaky_relu_LR0.1_EP300 | Leaky ReLU | 0.1 | 300 | 0.8352 | 0.8762 | 0.8571 | 0.7895 | 0.8219 | 0.9419 | [[62, 5], [8, 30]] | converged |
| FF_leaky_relu_LR0.1_EP500 | Leaky ReLU | 0.1 | 500 | 0.8326 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.9430 | [[63, 4], [8, 30]] | converged |
| FF_leaky_relu_LR0.5_EP100 | Leaky ReLU | 0.5 | 100 | 0.9464 | 0.7143 | 0.7857 | 0.2895 | 0.4231 | 0.6347 | [[64, 3], [27, 11]] | decreasing_not_converged |
| FF_leaky_relu_LR0.5_EP300 | Leaky ReLU | 0.5 | 300 | 0.9078 | 0.8381 | 0.8621 | 0.6579 | 0.7463 | 0.9281 | [[63, 4], [13, 25]] | decreasing_not_converged |
| FF_leaky_relu_LR0.5_EP500 | Leaky ReLU | 0.5 | 500 | 0.9001 | 0.8381 | 0.8621 | 0.6579 | 0.7463 | 0.9246 | [[63, 4], [13, 25]] | oscillating_or_unstable |
| FF_softsign_LR0.001_EP100 | Softsign | 0.001 | 100 | 0.9368 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8739 | [[54, 13], [6, 32]] | decreasing_not_converged |
| FF_softsign_LR0.001_EP300 | Softsign | 0.001 | 300 | 0.8631 | 0.8381 | 0.7838 | 0.7632 | 0.7733 | 0.8936 | [[59, 8], [9, 29]] | decreasing_not_converged |
| FF_softsign_LR0.001_EP500 | Softsign | 0.001 | 500 | 0.8207 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8967 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_softsign_LR0.01_EP100 | Softsign | 0.01 | 100 | 0.7609 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.9014 | [[59, 8], [11, 27]] | decreasing_not_converged |
| FF_softsign_LR0.01_EP300 | Softsign | 0.01 | 300 | 0.6764 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.9061 | [[59, 8], [11, 27]] | decreasing_not_converged |
| FF_softsign_LR0.01_EP500 | Softsign | 0.01 | 500 | 0.6466 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.9065 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_softsign_LR0.1_EP100 | Softsign | 0.1 | 100 | 0.6161 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.9101 | [[59, 8], [10, 28]] | decreasing_not_converged |
| FF_softsign_LR0.1_EP300 | Softsign | 0.1 | 300 | 0.5837 | 0.8571 | 0.8485 | 0.7368 | 0.7887 | 0.9167 | [[62, 5], [10, 28]] | decreasing_not_converged |
| FF_softsign_LR0.1_EP500 | Softsign | 0.1 | 500 | 0.5671 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.9395 | [[63, 4], [11, 27]] | converged |
| FF_softsign_LR0.5_EP100 | Softsign | 0.5 | 100 | 0.5683 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.9387 | [[63, 4], [11, 27]] | decreasing_not_converged |
| FF_softsign_LR0.5_EP300 | Softsign | 0.5 | 300 | 0.5528 | 0.8667 | 0.8750 | 0.7368 | 0.8000 | 0.9356 | [[63, 4], [10, 28]] | converged |
| FF_softsign_LR0.5_EP500 | Softsign | 0.5 | 500 | 0.5503 | 0.8667 | 0.8750 | 0.7368 | 0.8000 | 0.9364 | [[63, 4], [10, 28]] | converged |

### Training Dynamics, Convergence & Mathematical Exceptions
1. **Divergence (`diverged_overflow`, 3 configs)**: `Linear` at `lr=0.5` (`EP100, 300, 500`) diverged to `NaN` because `S3` robust scaling preserves extreme `Fare` outliers (`~22.6` scaled units), causing `lr=0.5` to exceed the linear MSE stability bound (`2 / λ_max(X^T X)`). Bounded activations (`Sigmoid`, `Tanh`, `Softsign`) saturated safely at `lr=0.5`.
2. **Single-Class Collapse / Low-Specificity (`collapsed_single_class`, 4 configs)**: `ReLU` at `lr=0.001` (`EP100..500`) and `lr=0.01` (`EP100`) predicted `output > 0` for every validation passenger (`Recall = 1.0000`, `Precision = 0.3619`) because small gradients under `(0, 1)` MSE left almost all samples slightly positive (`z > 0`). Even at `lr=0.1`, `ReLU` stayed near `0.4286` accuracy until `lr=0.5, EP500` (`Val F1 = 0.7826`).
3. **Oscillation (`oscillating_or_unstable`, 15 configs)**: All `Step` runs with `EP ≥ 300` or `lr ≥ 0.01` oscillated in 0-1 mistake rate because titanic features are not linearly separable (the Perceptron algorithm never reaches a zero-error hyperplane); `Tanh` (`lr=0.5`) and `Leaky ReLU` (`lr=0.5, EP500`) also exhibited minor tail oscillations.
4. **Learning Rate & Epoch Effects**: `lr=0.001` consistently underfit within `100–500` epochs (`decreasing_not_converged`), `lr=0.1` delivered the best balance of fast smooth convergence across `Tanh`, `Linear`, `Leaky ReLU`, and `Softsign`, and `Sigmoid` converged fastest and cleanest at `lr=0.5, EP500` (`BCE = 0.4365`, `Val F1 = 0.8378`).
5. **Winner Selection**: Filtering out diverged, oscillating, and collapsed runs, the highest Validation F1 is **`FF_leaky_relu_LR0.1_EP100`** (`Leaky ReLU`, `lr=0.1`, `epochs=100`, `Val F1 = 0.8718`, `Val Acc = 0.9048`, `Val ROC-AUC = 0.9328`, with `99/99` monotonically decreasing training loss steps—an effective early-stopping sweet spot before further MSE minimization at `EP300`/`500` dropped Val F1 to `0.8219`/`0.8333`). *(For reference, the highest-F1 fully converged run is `FF_tanh_LR0.1_EP500` with `Val F1 = 0.8493`.)*

---

## 4. Phase 3 — Final Held-Out Test Comparison (`n = 105`)
Evaluated once on the untouched complete-case test passengers:

| Model | Config ID | Preprocessing | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | CM [[TN, FP], [FN, TP]] |
|---|---|---|---:|---:|---:|---:|---:|---|
| **KNN (Validation-Set Winner)** | `KNN_VAL_manhattan_K03` | `M3_E3_S2` | 0.7429 | 0.7317 | 0.6522 | 0.6897 | 0.7929 | [[48, 11], [16, 30]] |
| **KNN (5-Fold CV Winner)** | `KNN_CV5_manhattan_K11` | `M3_E3_S2` | **0.7714** | **0.8056** | 0.6304 | **0.7073** | **0.8095** | [[52, 7], [17, 29]] |
| **Single-Layer Feedforward** | `FF_leaky_relu_LR0.1_EP100` | `M1_E3_S3` | 0.7238 | 0.6889 | **0.6739** | 0.6813 | 0.7623 | [[45, 14], [15, 31]] |

- **Key Takeaway**: **5-Fold CV KNN (`K=11`, Manhattan)** generalized best to the untouched test set (`Test F1 = 0.7073`, `Accuracy = 0.7714`, `ROC-AUC = 0.8095`), validating why multi-fold CV outperforms single-split validation (`K=3` overfit slightly to the 105-passenger validation fold).

---

## 5. Phase 4 — Error Analysis & Model Comparison

### KNN vs. Single-Unit Feedforward
- **KNN (`M3_E3_S2`)** classifies via local neighborhoods using Manhattan distance over Z-score standardized features, capturing nonlinear pockets without assuming a global separating hyperplane, at the cost of storing all `502` training examples at inference.
- **Single-Layer Feedforward (`M1_E3_S3`)** computes a single linear hyperplane `z = Xw + b` followed by an element-wise activation; it is compact (`10` weights + `1` bias) and fast at inference, but cannot curve its decision boundary for feature interactions.

### Test Subgroup Performance (`Sex × Pclass`)
| Sex | Pclass | Test N | Actual Survival | KNN Val (K=3) Acc | KNN CV (K=11) Acc | Feedforward Acc |
|---|---:|---:|---:|---:|---:|---:|
| female | 1 | 11 | 0.9091 | 0.9091 | 0.9091 | 0.9091 |
| female | 2 | 13 | 0.9231 | 0.9231 | 0.9231 | 0.9231 |
| female | 3 | 15 | 0.4000 | 0.4667 | 0.5333 | 0.4000 |
| male | 1 | 19 | 0.4211 | 0.6316 | 0.6316 | 0.5789 |
| male | 2 | 10 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| male | 3 | 37 | 0.2703 | 0.7297 | 0.7838 | 0.7297 |

### Observed Error Causes (Grounded in Test Predictions)
1. **Linear Decision Boundary Limitations (`10` test cases where `KNN CV K=11` succeeded and `Feedforward` failed)**:
   - **3rd-class young boys who survived** (`PassengerId 490`, age 9; `PassengerId 870`, age 4): The linear model's global negative weights on `Sex_male` and `Pclass` misclassified them (`pred=0`), while `KNN (K=11)` captured the local child-survival cluster (`pred=1`).
   - **3rd-class large-family females who died** (`PassengerId 635`, age 9, `SibSp=3, Parch=2`; `PassengerId 643`, age 2, `SibSp=3, Parch=2`): The linear model predicted survival (`pred=1`) due to `Sex=female`, whereas `KNN (K=11)` matched neighboring large 3rd-class families who did not survive (`pred=0`).
2. **Effect of `K` & Distance Smoothing (`K=3` vs. `K=11`)**: `KNN (K=3)` produced `11` False Positives (`5` in Pclass 1, `5` in Pclass 3), whereas `KNN (K=11)` cut False Positives to `7` (`0` male FPs, `1` Pclass 1 FP), boosting precision from `0.7317` to `0.8056`.
3. **Feature Scaling Outlier Sensitivity**: For `PassengerId 680` (1st-class male survivor with `Fare = 512.33`), Robust scaling (`S3`) leaves `Fare` unclipped (`~22.6` scaled units), pushing Feedforward to predict `1`, whereas Z-score KNN (`K=11`) matched lower-fare 1st-class male neighbors and predicted `0`.
4. **Missing Domain Signals & Class Prior Shift**: All models struggled most in overlapping middle strata (`female Pclass 3`: `40.0%–53.3%` acc; `male Pclass 1`: `57.9%–63.2%` acc) where excluded features (`Name` titles, `Ticket` group survival, `Cabin` deck) carry key signal. Additionally, the complete-case test survival rate (`43.8%`) is higher than training (`38.4%` raw / `40.6%` M3), contributing to higher False Negatives (`15–17` FN) than False Positives (`7–14` FP).

---

## 6. Saved Artifacts (`model_experiments/`)
- `results/`: `knn_val_20_configs.csv`, `knn_cv_20_configs_summary.csv`, `knn_cv_100_fold_evals.csv`, `knn_method_comparison.csv`, `feedforward_84_configs.csv`, `feedforward_loss_histories.json`, `final_test_evaluation.json`, `error_analysis.json`, `experiment_logs.jsonl`
- `models/`: `best_knn_val/`, `best_knn_cv/`, `best_feedforward/`
- `predictions/`: validation/test predictions & `error_analysis_false_positives.csv` / `error_analysis_false_negatives.csv`
- `checkpoints/`: `knn_val/`, `knn_cv/`, `feedforward/`
- `visualizations/`: 5 PNG figures covering K-curves, 84-config heatmap, training loss curves, test confusion matrices, and subgroup error analysis
