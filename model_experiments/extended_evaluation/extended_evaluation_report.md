# Titanic Supervised Learning — Extended Evaluation & Macro-F1 Report

## 1. Existing Scoring Inspection & Preservation
- **Existing Scoring Function**: `compute_classification_metrics` (notebook cell `wJgqSMN-fUIL`) computed `accuracy`, Class 1 (Survived) `precision`, `recall`, `f1`, `roc_auc`, and confusion matrix counts `tp, tn, fp, fn`.
- **Datasets Preserved**: Stratified 70/15/15 split (`random_state=42`, `data/split_indices.json`): `623` raw train (`502` complete-case for KNN `M3`), `105` complete-case validation passengers, `105` complete-case held-out test passengers.
- **Zero Retraining**: Every missing metric (**Class 0 Precision, Recall, F1** and **Macro Precision, Macro Recall, Macro-F1**, including per-fold CV mean ± SD) was calculated directly from the existing saved confusion matrices (`TP, TN, FP, FN`) and verified against the saved row-level validation/test prediction CSVs in `model_experiments/predictions/`.
- **Data Availability Note**: For Stratified 5-Fold CV (`knn_cv_100_fold_evals.csv`), exact per-fold `tp, tn, fp, fn` counts were saved for all `100` fold evaluations, enabling exact per-fold Class 0 and Macro metrics plus Mean ± SD without retraining; raw fold-level passenger ID prediction arrays were not saved separately.
- **Positive / Negative Class Definition**:
  - **Class 1 (Positive)**: `Survived` (`1`)
  - **Class 0 (Negative)**: `Did not survive` (`0`)
- **Zero-Division Policy**: If any denominator (TP+FP, TP+FN, TN+FN, TN+FP, P+R, or total) equals 0, the corresponding metric returns 0.0 safely without raising ZeroDivisionError.

---

## 2. Evaluation Metric Definitions

### Confusion Matrix
| | Predicted: Did not survive (0) | Predicted: Survived (1) |
|---|---|---|
| **Actual: Did not survive (0)** | TN | FP |
| **Actual: Survived (1)** | FN | TP |

- **TP**: Predicted survived, and actually survived.
- **TN**: Predicted did not survive, and actually did not survive.
- **FP**: Predicted survived, but actually did not survive.
- **FN**: Predicted did not survive, but actually survived.

### Accuracy
`Accuracy = (TP + TN) / (TP + TN + FP + FN)`
Measures the proportion of all predictions that were correct.

### Precision (Survivor Class 1)
`Precision = TP / (TP + FP)`
Answers: Out of all passengers predicted to have survived, how many actually survived?

### Recall (Survivor Class 1)
`Recall = TP / (TP + FN)`
Answers: Out of all actual survivors, how many did the model successfully identify?

### F1-Score (Survivor Class 1)
`F1 = 2 * (Precision * Recall) / (Precision + Recall)`
Balances precision and recall using their harmonic mean.

### Macro-F1
`Macro-F1 = (F1_class_0 + F1_class_1) / 2`
Calculates precision, recall, and F1 separately for both classes (`Class 0` and `Class 1`) and averages them equally.

### Why Accuracy Alone Can Be Misleading on Titanic
The Titanic dataset contains more non-survivors than survivors: **61.6%** non-survivors vs. **38.4%** survivors in raw training (`63.8%` vs. `36.2%` in the `n=105` complete-case validation set; `56.2%` vs. `43.8%` in the `n=105` complete-case test set). Because of this class imbalance, a trivial model that predicts *Did not survive* (`0`) for everyone would achieve `63.8%` validation accuracy while identifying **0%** of survivors (`Survivor F1 = 0.0000`, `Macro-F1 = 0.3895`). Conversely, `ReLU` at `lr=0.001` predicted *Survived* (`1`) for all passengers (`Validation Accuracy = 0.3619`, `Survivor F1 = 0.5315`, `Class 0 F1 = 0.0000`, `Macro-F1 = 0.2657`). Using **Survivor F1** as the primary metric together with **Macro-F1** ensures models perform well on survivors without collapsing on non-survivors.

---

## 3. Final Held-Out Test Comparison (`n = 105`, Same Test Passengers)

| Metric | Selected KNN (5-Fold CV: Manhattan, K=11) | Selected KNN (Val-Selected: Manhattan, K=3) | Selected Feedforward (Leaky ReLU, lr=0.1, ep=100) |
|---|---:|---:|---:|
| **Accuracy** | **0.7714** | 0.7429 | 0.7238 |
| **Survivor precision (Class 1)** | **0.8056** | 0.7317 | 0.6889 |
| **Survivor recall (Class 1)** | 0.6304 | 0.6522 | **0.6739** |
| **Survivor F1-score (Class 1)** | **0.7073** | 0.6897 | 0.6813 |
| **Class 0 precision (Did not survive)** | 0.7536 | 0.7500 | 0.7500 |
| **Class 0 recall (Did not survive)** | **0.8814** | 0.8136 | 0.7627 |
| **Class 0 F1-score (Did not survive)** | **0.8125** | 0.7805 | 0.7563 |
| **Macro precision** | **0.7796** | 0.7409 | 0.7194 |
| **Macro recall** | **0.7559** | 0.7329 | 0.7183 |
| **Macro-F1** | **0.7599** | 0.7351 | 0.7188 |
| **ROC-AUC** | **0.8095** | 0.7929 | 0.7623 |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[52, 7], [17, 29]]` | `[[48, 11], [16, 30]]` | `[[45, 14], [15, 31]]` |

### Validation Metrics Reference (`n = 105`)
- **Selected KNN (5-Fold CV: `K=11`, Manhattan)**: Acc = `0.8857`, Survivor F1 = `0.8286`, Class 0 F1 = `0.9143`, Macro-F1 = `0.8714`
- **Selected KNN (Val-Selected: `K=3`, Manhattan)**: Acc = `0.9048`, Survivor F1 = `0.8684`, Class 0 F1 = `0.9254`, Macro-F1 = `0.8969`
- **Selected Feedforward (`Leaky ReLU`, `lr=0.1`, `ep=100`)**: Acc = `0.9048`, Survivor F1 = `0.8718`, Class 0 F1 = `0.9242`, Macro-F1 = `0.8980`

### Comparative Analysis (Supported by Held-Out Test Results)
1. **Which model identifies survivors more effectively?**
   - **In terms of overall survivor prediction balance (Survivor F1)**, **Selected KNN (5-Fold CV: `K=11`, Manhattan)** is best (`Survivor F1 = 0.7073`, `ROC-AUC = 0.8095`), followed by **KNN (Val-Selected: `K=3`)** (`0.6897`) and **Feedforward** (`0.6813`). If judged strictly by raw fraction of actual survivors caught (recall), Feedforward catches 2 more survivors (`31/46 = 0.6739`) than `KNN CV` (`29/46 = 0.6304`), but at the cost of double the false alarms (`14 FP` vs `7 FP`).
2. **Which model has higher survivor precision?**
   - **Selected KNN (5-Fold CV, `K=11`)**: **`0.8056`** (`29 / (29 + 7)`), substantially higher than `KNN Val (K=3)` (`0.7317`, `30 / 41`) and `Feedforward` (`0.6889`, `31 / 45`).
3. **Which model has higher survivor recall?**
   - **Selected Feedforward (`Leaky ReLU`)**: **`0.6739`** (`31 / 46`), ahead of `KNN Val (K=3)` (`0.6522`, `30 / 46`) and `KNN CV (K=11)` (`0.6304`, `29 / 46`).
4. **Which model has higher survivor F1?**
   - **Selected KNN (5-Fold CV, `K=11`)**: **`0.7073`**, beating `KNN Val (K=3)` (`0.6897`) and `Feedforward` (`0.6813`).
5. **Which model performs better across both classes?**
   - **Selected KNN (5-Fold CV, `K=11`)**: **`Macro-F1 = 0.7599`** (`Class 0 F1 = 0.8125`, `Class 1 F1 = 0.7073`), outperforming `KNN Val (K=3)` (`Macro-F1 = 0.7351`) and `Feedforward` (`Macro-F1 = 0.7188`) on both classes simultaneously.
6. **Which model produces more false positives and false negatives?**
   - **Most False Positives**: **Feedforward** (`14 FP`), vs `KNN Val` (`11 FP`) and `KNN CV` (`7 FP`).
   - **Most False Negatives**: **KNN CV (`K=11`)** (`17 FN`), closely followed by `KNN Val (K=3)` (`16 FN`) and `Feedforward` (`15 FN`).
   - **Total Errors (`FP + FN`)**: `Feedforward` has the most (`29` errors), `KNN Val` (`27`), and `KNN CV` the fewest (`24`).
7. **Does accuracy give the same conclusion as F1-score?**
   - On the **final held-out test ranking**, Accuracy (`0.7714 > 0.7429 > 0.7238`), Survivor F1 (`0.7073 > 0.6897 > 0.6813`), and Macro-F1 (`0.7599 > 0.7351 > 0.7188`) all agree that **`KNN CV (K=11)` > `KNN Val (K=3)` > `Feedforward`**. However, on the **validation set**, Accuracy (`0.9048` tie between `KNN Val` and `Feedforward`) hides that `Feedforward` (`val Survivor F1 = 0.8718`, `Macro-F1 = 0.8980`) edged out `KNN Val` (`val Survivor F1 = 0.8684`, `Macro-F1 = 0.8969`) due to higher recall (`0.8947` vs `0.8684`), and across Phase 2 (`ReLU lr=0.001`), single-class predictions clearly demonstrate why accuracy alone fails when class distributions are skewed.

---

## 4. Extended Existing Tables

### A. KNN Validation-Set Extended Metrics (20 Configurations, `n = 105`)
| Config ID | Dist | K | Acc | C1 Prec | C1 Rec | C1 F1 | C0 Prec | C0 Rec | C0 F1 | Macro Prec | Macro Rec | Macro-F1 | CM [[TN,FP],[FN,TP]] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| KNN_VAL_euclidean_K01 | euclidean | 1 | 0.7714 | 0.6667 | 0.7368 | 0.7000 | 0.8413 | 0.7910 | 0.8154 | 0.7540 | 0.7639 | 0.7577 | [[53, 14], [10, 28]] |
| KNN_VAL_euclidean_K03 | euclidean | 3 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8824 | 0.8955 | 0.8889 | 0.8466 | 0.8425 | 0.8444 | [[60, 7], [8, 30]] |
| KNN_VAL_euclidean_K05 | euclidean | 5 | 0.8762 | 0.8378 | 0.8158 | 0.8267 | 0.8971 | 0.9104 | 0.9037 | 0.8674 | 0.8631 | 0.8652 | [[61, 6], [7, 31]] |
| KNN_VAL_euclidean_K07 | euclidean | 7 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8824 | 0.8955 | 0.8889 | 0.8466 | 0.8425 | 0.8444 | [[60, 7], [8, 30]] |
| KNN_VAL_euclidean_K09 | euclidean | 9 | 0.8762 | 0.8788 | 0.7632 | 0.8169 | 0.8750 | 0.9403 | 0.9065 | 0.8769 | 0.8517 | 0.8617 | [[63, 4], [9, 29]] |
| KNN_VAL_euclidean_K11 | euclidean | 11 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.8873 | 0.9403 | 0.9130 | 0.8848 | 0.8649 | 0.8732 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K13 | euclidean | 13 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.8873 | 0.9403 | 0.9130 | 0.8848 | 0.8649 | 0.8732 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K15 | euclidean | 15 | 0.9048 | 0.9375 | 0.7895 | 0.8571 | 0.8904 | 0.9701 | 0.9286 | 0.9140 | 0.8798 | 0.8929 | [[65, 2], [8, 30]] |
| KNN_VAL_euclidean_K17 | euclidean | 17 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.8873 | 0.9403 | 0.9130 | 0.8848 | 0.8649 | 0.8732 | [[63, 4], [8, 30]] |
| KNN_VAL_euclidean_K19 | euclidean | 19 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.8514 | 0.9403 | 0.8936 | 0.8612 | 0.8254 | 0.8381 | [[63, 4], [11, 27]] |
| KNN_VAL_manhattan_K01 | manhattan | 1 | 0.7810 | 0.6829 | 0.7368 | 0.7089 | 0.8438 | 0.8060 | 0.8244 | 0.7633 | 0.7714 | 0.7666 | [[54, 13], [10, 28]] |
| KNN_VAL_manhattan_K03 | manhattan | 3 | 0.9048 | 0.8684 | 0.8684 | 0.8684 | 0.9254 | 0.9254 | 0.9254 | 0.8969 | 0.8969 | 0.8969 | [[62, 5], [5, 33]] |
| KNN_VAL_manhattan_K05 | manhattan | 5 | 0.8762 | 0.8571 | 0.7895 | 0.8219 | 0.8857 | 0.9254 | 0.9051 | 0.8714 | 0.8574 | 0.8635 | [[62, 5], [8, 30]] |
| KNN_VAL_manhattan_K07 | manhattan | 7 | 0.8857 | 0.8611 | 0.8158 | 0.8378 | 0.8986 | 0.9254 | 0.9118 | 0.8798 | 0.8706 | 0.8748 | [[62, 5], [7, 31]] |
| KNN_VAL_manhattan_K09 | manhattan | 9 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.8767 | 0.9552 | 0.9143 | 0.8915 | 0.8592 | 0.8714 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K11 | manhattan | 11 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.8767 | 0.9552 | 0.9143 | 0.8915 | 0.8592 | 0.8714 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K13 | manhattan | 13 | 0.8762 | 0.9032 | 0.7368 | 0.8116 | 0.8649 | 0.9552 | 0.9078 | 0.8840 | 0.8460 | 0.8597 | [[64, 3], [10, 28]] |
| KNN_VAL_manhattan_K15 | manhattan | 15 | 0.8857 | 0.9333 | 0.7368 | 0.8235 | 0.8667 | 0.9701 | 0.9155 | 0.9000 | 0.8535 | 0.8695 | [[65, 2], [10, 28]] |
| KNN_VAL_manhattan_K17 | manhattan | 17 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.8767 | 0.9552 | 0.9143 | 0.8915 | 0.8592 | 0.8714 | [[64, 3], [9, 29]] |
| KNN_VAL_manhattan_K19 | manhattan | 19 | 0.8857 | 0.9062 | 0.7632 | 0.8286 | 0.8767 | 0.9552 | 0.9143 | 0.8915 | 0.8592 | 0.8714 | [[64, 3], [9, 29]] |

### B. KNN Stratified 5-Fold CV Extended Metrics (20 Configurations × 5 Folds = 100 Fold Evals)
| Config ID | Dist | K | Acc (Mean ± SD) | C1 F1 (Mean ± SD) | C0 F1 (Mean ± SD) | Macro Prec (Mean ± SD) | Macro Rec (Mean ± SD) | Macro-F1 (Mean ± SD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| KNN_CV5_euclidean_K01 | euclidean | 1 | 0.7431 ± 0.0439 | 0.6761 ± 0.0537 | 0.7863 ± 0.0393 | 0.7374 ± 0.0485 | 0.7306 ± 0.0459 | 0.7312 ± 0.0445 |
| KNN_CV5_euclidean_K03 | euclidean | 3 | 0.7849 ± 0.0436 | 0.7190 ± 0.0668 | 0.8254 ± 0.0315 | 0.7808 ± 0.0421 | 0.7697 ± 0.0536 | 0.7722 ± 0.0489 |
| KNN_CV5_euclidean_K05 | euclidean | 5 | 0.7909 ± 0.0568 | 0.7177 ± 0.0888 | 0.8334 ± 0.0416 | 0.7915 ± 0.0575 | 0.7717 ± 0.0673 | 0.7755 ± 0.0646 |
| KNN_CV5_euclidean_K07 | euclidean | 7 | 0.7830 ± 0.0565 | 0.7106 ± 0.0858 | 0.8260 ± 0.0413 | 0.7808 ± 0.0582 | 0.7650 ± 0.0666 | 0.7683 ± 0.0633 |
| KNN_CV5_euclidean_K09 | euclidean | 9 | 0.7989 ± 0.0622 | 0.7317 ± 0.0904 | 0.8388 ± 0.0470 | 0.7982 ± 0.0632 | 0.7815 ± 0.0719 | 0.7852 ± 0.0685 |
| KNN_CV5_euclidean_K11 | euclidean | 11 | 0.7929 ± 0.0428 | 0.7266 ± 0.0624 | 0.8331 ± 0.0326 | 0.7902 ± 0.0424 | 0.7755 ± 0.0484 | 0.7799 ± 0.0472 |
| KNN_CV5_euclidean_K13 | euclidean | 13 | 0.7969 ± 0.0427 | 0.7239 ± 0.0708 | 0.8389 ± 0.0297 | 0.7991 ± 0.0374 | 0.7767 ± 0.0536 | 0.7814 ± 0.0498 |
| KNN_CV5_euclidean_K15 | euclidean | 15 | 0.8029 ± 0.0409 | 0.7289 ± 0.0677 | 0.8448 ± 0.0287 | 0.8078 ± 0.0353 | 0.7809 ± 0.0504 | 0.7868 ± 0.0478 |
| KNN_CV5_euclidean_K17 | euclidean | 17 | 0.7929 ± 0.0459 | 0.7139 ± 0.0764 | 0.8373 ± 0.0322 | 0.7970 ± 0.0405 | 0.7702 ± 0.0563 | 0.7756 ± 0.0538 |
| KNN_CV5_euclidean_K19 | euclidean | 19 | 0.7909 ± 0.0453 | 0.7134 ± 0.0742 | 0.8349 ± 0.0322 | 0.7940 ± 0.0407 | 0.7693 ± 0.0562 | 0.7741 ± 0.0526 |
| KNN_CV5_manhattan_K01 | manhattan | 1 | 0.7450 ± 0.0452 | 0.6793 ± 0.0559 | 0.7876 ± 0.0401 | 0.7394 ± 0.0496 | 0.7330 ± 0.0475 | 0.7335 ± 0.0461 |
| KNN_CV5_manhattan_K03 | manhattan | 3 | 0.7869 ± 0.0371 | 0.7235 ± 0.0554 | 0.8264 ± 0.0274 | 0.7821 ± 0.0364 | 0.7720 ± 0.0439 | 0.7750 ± 0.0412 |
| KNN_CV5_manhattan_K05 | manhattan | 5 | 0.7849 ± 0.0485 | 0.7116 ± 0.0758 | 0.8280 ± 0.0354 | 0.7838 ± 0.0487 | 0.7658 ± 0.0568 | 0.7698 ± 0.0551 |
| KNN_CV5_manhattan_K07 | manhattan | 7 | 0.7829 ± 0.0417 | 0.7075 ± 0.0650 | 0.8268 ± 0.0312 | 0.7843 ± 0.0471 | 0.7625 ± 0.0478 | 0.7672 ± 0.0471 |
| KNN_CV5_manhattan_K09 | manhattan | 9 | 0.7989 ± 0.0539 | 0.7337 ± 0.0792 | 0.8381 ± 0.0404 | 0.7980 ± 0.0556 | 0.7823 ± 0.0625 | 0.7859 ± 0.0595 |
| KNN_CV5_manhattan_K11 | manhattan | 11 | 0.8029 ± 0.0391 | 0.7378 ± 0.0622 | 0.8417 ± 0.0277 | 0.8027 ± 0.0370 | 0.7856 ± 0.0482 | 0.7898 ± 0.0447 |
| KNN_CV5_manhattan_K13 | manhattan | 13 | 0.8048 ± 0.0290 | 0.7378 ± 0.0487 | 0.8441 ± 0.0209 | 0.8079 ± 0.0291 | 0.7856 ± 0.0359 | 0.7910 ± 0.0338 |
| KNN_CV5_manhattan_K15 | manhattan | 15 | 0.8029 ± 0.0387 | 0.7315 ± 0.0606 | 0.8441 ± 0.0281 | 0.8064 ± 0.0372 | 0.7817 ± 0.0456 | 0.7878 ± 0.0441 |
| KNN_CV5_manhattan_K17 | manhattan | 17 | 0.8009 ± 0.0408 | 0.7246 ± 0.0719 | 0.8436 ± 0.0271 | 0.8071 ± 0.0351 | 0.7785 ± 0.0523 | 0.7841 ± 0.0492 |
| KNN_CV5_manhattan_K19 | manhattan | 19 | 0.7969 ± 0.0358 | 0.7221 ± 0.0603 | 0.8396 ± 0.0249 | 0.8010 ± 0.0333 | 0.7751 ± 0.0442 | 0.7808 ± 0.0421 |
*(Full per-fold metrics for all 100 folds are saved in `extended_evaluation/knn_cv_100_fold_evals_extended.csv`.)*

### C. Single-Layer Feedforward Extended Metrics (84 Configurations, `n = 105`)
| Config ID | Act | LR | Ep | Acc | C1 Prec | C1 Rec | C1 F1 | C0 F1 | Macro Prec | Macro Rec | Macro-F1 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FF_step_LR0.001_EP100 | Step | 0.001 | 100 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | decreasing_not_converged |
| FF_step_LR0.001_EP300 | Step | 0.001 | 300 | 0.8286 | 0.7941 | 0.7105 | 0.7500 | 0.8696 | 0.8196 | 0.8030 | 0.8098 | oscillating_or_unstable |
| FF_step_LR0.001_EP500 | Step | 0.001 | 500 | 0.8571 | 0.7347 | 0.9474 | 0.8276 | 0.8780 | 0.8495 | 0.8767 | 0.8528 | oscillating_or_unstable |
| FF_step_LR0.01_EP100 | Step | 0.01 | 100 | 0.7333 | 0.8125 | 0.3421 | 0.4815 | 0.8205 | 0.7658 | 0.6487 | 0.6510 | oscillating_or_unstable |
| FF_step_LR0.01_EP300 | Step | 0.01 | 300 | 0.8762 | 0.7778 | 0.9211 | 0.8434 | 0.8976 | 0.8639 | 0.8859 | 0.8705 | oscillating_or_unstable |
| FF_step_LR0.01_EP500 | Step | 0.01 | 500 | 0.7905 | 0.8077 | 0.5526 | 0.6563 | 0.8493 | 0.7963 | 0.7390 | 0.7528 | oscillating_or_unstable |
| FF_step_LR0.1_EP100 | Step | 0.1 | 100 | 0.7810 | 0.6316 | 0.9474 | 0.7579 | 0.8000 | 0.7950 | 0.8170 | 0.7789 | oscillating_or_unstable |
| FF_step_LR0.1_EP300 | Step | 0.1 | 300 | 0.8190 | 0.8065 | 0.6579 | 0.7246 | 0.8652 | 0.8154 | 0.7842 | 0.7949 | oscillating_or_unstable |
| FF_step_LR0.1_EP500 | Step | 0.1 | 500 | 0.6000 | 0.4744 | 0.9737 | 0.6379 | 0.5532 | 0.7187 | 0.6809 | 0.5956 | oscillating_or_unstable |
| FF_step_LR0.5_EP100 | Step | 0.5 | 100 | 0.8571 | 0.7447 | 0.9211 | 0.8235 | 0.8800 | 0.8465 | 0.8710 | 0.8518 | oscillating_or_unstable |
| FF_step_LR0.5_EP300 | Step | 0.5 | 300 | 0.8286 | 0.7632 | 0.7632 | 0.7632 | 0.8657 | 0.8144 | 0.8144 | 0.8144 | oscillating_or_unstable |
| FF_step_LR0.5_EP500 | Step | 0.5 | 500 | 0.8095 | 0.6607 | 0.9737 | 0.7872 | 0.8276 | 0.8202 | 0.8451 | 0.8074 | oscillating_or_unstable |
| FF_sigmoid_LR0.001_EP100 | Sigmoid | 0.001 | 100 | 0.5810 | 0.4375 | 0.5526 | 0.4884 | 0.6452 | 0.5696 | 0.5748 | 0.5668 | decreasing_not_converged |
| FF_sigmoid_LR0.001_EP300 | Sigmoid | 0.001 | 300 | 0.7810 | 0.6415 | 0.8947 | 0.7473 | 0.8067 | 0.7823 | 0.8056 | 0.7770 | decreasing_not_converged |
| FF_sigmoid_LR0.001_EP500 | Sigmoid | 0.001 | 500 | 0.8190 | 0.7021 | 0.8684 | 0.7765 | 0.8480 | 0.8080 | 0.8297 | 0.8122 | converged |
| FF_sigmoid_LR0.01_EP100 | Sigmoid | 0.01 | 100 | 0.8381 | 0.7561 | 0.8158 | 0.7848 | 0.8702 | 0.8234 | 0.8333 | 0.8275 | decreasing_not_converged |
| FF_sigmoid_LR0.01_EP300 | Sigmoid | 0.01 | 300 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_sigmoid_LR0.01_EP500 | Sigmoid | 0.01 | 500 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.8613 | 0.8071 | 0.7956 | 0.8005 | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP100 | Sigmoid | 0.1 | 100 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP300 | Sigmoid | 0.1 | 300 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | decreasing_not_converged |
| FF_sigmoid_LR0.1_EP500 | Sigmoid | 0.1 | 500 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8889 | 0.8466 | 0.8425 | 0.8444 | converged |
| FF_sigmoid_LR0.5_EP100 | Sigmoid | 0.5 | 100 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8889 | 0.8466 | 0.8425 | 0.8444 | decreasing_not_converged |
| FF_sigmoid_LR0.5_EP300 | Sigmoid | 0.5 | 300 | 0.8762 | 0.8378 | 0.8158 | 0.8267 | 0.9037 | 0.8674 | 0.8631 | 0.8652 | converged |
| FF_sigmoid_LR0.5_EP500 | Sigmoid | 0.5 | 500 | 0.8857 | 0.8611 | 0.8158 | 0.8378 | 0.9118 | 0.8798 | 0.8706 | 0.8748 | converged |
| FF_tanh_LR0.001_EP100 | Tanh | 0.001 | 100 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8504 | 0.8056 | 0.8240 | 0.8107 | decreasing_not_converged |
| FF_tanh_LR0.001_EP300 | Tanh | 0.001 | 300 | 0.8476 | 0.8056 | 0.7632 | 0.7838 | 0.8824 | 0.8376 | 0.8293 | 0.8331 | decreasing_not_converged |
| FF_tanh_LR0.001_EP500 | Tanh | 0.001 | 500 | 0.8286 | 0.7941 | 0.7105 | 0.7500 | 0.8696 | 0.8196 | 0.8030 | 0.8098 | decreasing_not_converged |
| FF_tanh_LR0.01_EP100 | Tanh | 0.01 | 100 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.8613 | 0.8071 | 0.7956 | 0.8005 | decreasing_not_converged |
| FF_tanh_LR0.01_EP300 | Tanh | 0.01 | 300 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_tanh_LR0.01_EP500 | Tanh | 0.01 | 500 | 0.8381 | 0.8000 | 0.7368 | 0.7671 | 0.8759 | 0.8286 | 0.8162 | 0.8215 | decreasing_not_converged |
| FF_tanh_LR0.1_EP100 | Tanh | 0.1 | 100 | 0.8571 | 0.8286 | 0.7632 | 0.7945 | 0.8905 | 0.8500 | 0.8368 | 0.8425 | decreasing_not_converged |
| FF_tanh_LR0.1_EP300 | Tanh | 0.1 | 300 | 0.8762 | 0.8788 | 0.7632 | 0.8169 | 0.9065 | 0.8769 | 0.8517 | 0.8617 | converged |
| FF_tanh_LR0.1_EP500 | Tanh | 0.1 | 500 | 0.8952 | 0.8857 | 0.8158 | 0.8493 | 0.9197 | 0.8929 | 0.8780 | 0.8845 | converged |
| FF_tanh_LR0.5_EP100 | Tanh | 0.5 | 100 | 0.8571 | 0.7949 | 0.8158 | 0.8052 | 0.8872 | 0.8444 | 0.8482 | 0.8462 | oscillating_or_unstable |
| FF_tanh_LR0.5_EP300 | Tanh | 0.5 | 300 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | oscillating_or_unstable |
| FF_tanh_LR0.5_EP500 | Tanh | 0.5 | 500 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | oscillating_or_unstable |
| FF_linear_LR0.001_EP100 | Linear | 0.001 | 100 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8504 | 0.8056 | 0.8240 | 0.8107 | decreasing_not_converged |
| FF_linear_LR0.001_EP300 | Linear | 0.001 | 300 | 0.8381 | 0.8000 | 0.7368 | 0.7671 | 0.8759 | 0.8286 | 0.8162 | 0.8215 | decreasing_not_converged |
| FF_linear_LR0.001_EP500 | Linear | 0.001 | 500 | 0.8381 | 0.8182 | 0.7105 | 0.7606 | 0.8777 | 0.8327 | 0.8105 | 0.8191 | decreasing_not_converged |
| FF_linear_LR0.01_EP100 | Linear | 0.01 | 100 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_linear_LR0.01_EP300 | Linear | 0.01 | 300 | 0.8476 | 0.7895 | 0.7895 | 0.7895 | 0.8806 | 0.8350 | 0.8350 | 0.8350 | decreasing_not_converged |
| FF_linear_LR0.01_EP500 | Linear | 0.01 | 500 | 0.8571 | 0.8108 | 0.7895 | 0.8000 | 0.8889 | 0.8466 | 0.8425 | 0.8444 | converged |
| FF_linear_LR0.1_EP100 | Linear | 0.1 | 100 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | converged |
| FF_linear_LR0.1_EP300 | Linear | 0.1 | 300 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | converged |
| FF_linear_LR0.1_EP500 | Linear | 0.1 | 500 | 0.8667 | 0.8158 | 0.8158 | 0.8158 | 0.8955 | 0.8557 | 0.8557 | 0.8557 | converged |
| FF_linear_LR0.5_EP100 | Linear | 0.5 | 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | diverged_overflow |
| FF_linear_LR0.5_EP300 | Linear | 0.5 | 300 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | diverged_overflow |
| FF_linear_LR0.5_EP500 | Linear | 0.5 | 500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | diverged_overflow |
| FF_relu_LR0.001_EP100 | ReLU | 0.001 | 100 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.0000 | 0.1810 | 0.5000 | 0.2657 | collapsed_single_class |
| FF_relu_LR0.001_EP300 | ReLU | 0.001 | 300 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.0000 | 0.1810 | 0.5000 | 0.2657 | collapsed_single_class |
| FF_relu_LR0.001_EP500 | ReLU | 0.001 | 500 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.0000 | 0.1810 | 0.5000 | 0.2657 | collapsed_single_class |
| FF_relu_LR0.01_EP100 | ReLU | 0.01 | 100 | 0.3619 | 0.3619 | 1.0000 | 0.5315 | 0.0000 | 0.1810 | 0.5000 | 0.2657 | collapsed_single_class |
| FF_relu_LR0.01_EP300 | ReLU | 0.01 | 300 | 0.3905 | 0.3725 | 1.0000 | 0.5429 | 0.0857 | 0.6863 | 0.5224 | 0.3143 | converged |
| FF_relu_LR0.01_EP500 | ReLU | 0.01 | 500 | 0.4095 | 0.3800 | 1.0000 | 0.5507 | 0.1389 | 0.6900 | 0.5373 | 0.3448 | converged |
| FF_relu_LR0.1_EP100 | ReLU | 0.1 | 100 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.1892 | 0.6939 | 0.5522 | 0.3740 | converged |
| FF_relu_LR0.1_EP300 | ReLU | 0.1 | 300 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.1892 | 0.6939 | 0.5522 | 0.3740 | converged |
| FF_relu_LR0.1_EP500 | ReLU | 0.1 | 500 | 0.4286 | 0.3878 | 1.0000 | 0.5588 | 0.1892 | 0.6939 | 0.5522 | 0.3740 | converged |
| FF_relu_LR0.5_EP100 | ReLU | 0.5 | 100 | 0.6857 | 0.5424 | 0.8421 | 0.6598 | 0.7080 | 0.7060 | 0.7196 | 0.6839 | decreasing_not_converged |
| FF_relu_LR0.5_EP300 | ReLU | 0.5 | 300 | 0.7048 | 0.6000 | 0.5526 | 0.5753 | 0.7737 | 0.6786 | 0.6718 | 0.6745 | decreasing_not_converged |
| FF_relu_LR0.5_EP500 | ReLU | 0.5 | 500 | 0.8095 | 0.6667 | 0.9474 | 0.7826 | 0.8305 | 0.8137 | 0.8394 | 0.8066 | decreasing_not_converged |
| FF_leaky_relu_LR0.001_EP100 | Leaky ReLU | 0.001 | 100 | 0.5714 | 0.2308 | 0.0789 | 0.1176 | 0.7170 | 0.4252 | 0.4648 | 0.4173 | converged |
| FF_leaky_relu_LR0.001_EP300 | Leaky ReLU | 0.001 | 300 | 0.6952 | 0.5441 | 0.9737 | 0.6981 | 0.6923 | 0.7585 | 0.7555 | 0.6952 | decreasing_not_converged |
| FF_leaky_relu_LR0.001_EP500 | Leaky ReLU | 0.001 | 500 | 0.6857 | 0.5362 | 0.9737 | 0.6916 | 0.6796 | 0.7542 | 0.7480 | 0.6856 | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP100 | Leaky ReLU | 0.01 | 100 | 0.7524 | 0.5968 | 0.9737 | 0.7400 | 0.7636 | 0.7868 | 0.8003 | 0.7518 | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP300 | Leaky ReLU | 0.01 | 300 | 0.8667 | 0.7609 | 0.9211 | 0.8333 | 0.8889 | 0.8550 | 0.8784 | 0.8611 | decreasing_not_converged |
| FF_leaky_relu_LR0.01_EP500 | Leaky ReLU | 0.01 | 500 | 0.8667 | 0.7727 | 0.8947 | 0.8293 | 0.8906 | 0.8536 | 0.8727 | 0.8599 | converged |
| FF_leaky_relu_LR0.1_EP100 | Leaky ReLU | 0.1 | 100 | 0.9048 | 0.8500 | 0.8947 | 0.8718 | 0.9242 | 0.8942 | 0.9026 | 0.8980 | decreasing_not_converged |
| FF_leaky_relu_LR0.1_EP300 | Leaky ReLU | 0.1 | 300 | 0.8762 | 0.8571 | 0.7895 | 0.8219 | 0.9051 | 0.8714 | 0.8574 | 0.8635 | converged |
| FF_leaky_relu_LR0.1_EP500 | Leaky ReLU | 0.1 | 500 | 0.8857 | 0.8824 | 0.7895 | 0.8333 | 0.9130 | 0.8848 | 0.8649 | 0.8732 | converged |
| FF_leaky_relu_LR0.5_EP100 | Leaky ReLU | 0.5 | 100 | 0.7143 | 0.7857 | 0.2895 | 0.4231 | 0.8101 | 0.7445 | 0.6223 | 0.6166 | decreasing_not_converged |
| FF_leaky_relu_LR0.5_EP300 | Leaky ReLU | 0.5 | 300 | 0.8381 | 0.8621 | 0.6579 | 0.7463 | 0.8811 | 0.8455 | 0.7991 | 0.8137 | decreasing_not_converged |
| FF_leaky_relu_LR0.5_EP500 | Leaky ReLU | 0.5 | 500 | 0.8381 | 0.8621 | 0.6579 | 0.7463 | 0.8811 | 0.8455 | 0.7991 | 0.8137 | oscillating_or_unstable |
| FF_softsign_LR0.001_EP100 | Softsign | 0.001 | 100 | 0.8190 | 0.7111 | 0.8421 | 0.7711 | 0.8504 | 0.8056 | 0.8240 | 0.8107 | decreasing_not_converged |
| FF_softsign_LR0.001_EP300 | Softsign | 0.001 | 300 | 0.8381 | 0.7838 | 0.7632 | 0.7733 | 0.8741 | 0.8257 | 0.8219 | 0.8237 | decreasing_not_converged |
| FF_softsign_LR0.001_EP500 | Softsign | 0.001 | 500 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_softsign_LR0.01_EP100 | Softsign | 0.01 | 100 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.8613 | 0.8071 | 0.7956 | 0.8005 | decreasing_not_converged |
| FF_softsign_LR0.01_EP300 | Softsign | 0.01 | 300 | 0.8190 | 0.7714 | 0.7105 | 0.7397 | 0.8613 | 0.8071 | 0.7956 | 0.8005 | decreasing_not_converged |
| FF_softsign_LR0.01_EP500 | Softsign | 0.01 | 500 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_softsign_LR0.1_EP100 | Softsign | 0.1 | 100 | 0.8286 | 0.7778 | 0.7368 | 0.7568 | 0.8676 | 0.8164 | 0.8087 | 0.8122 | decreasing_not_converged |
| FF_softsign_LR0.1_EP300 | Softsign | 0.1 | 300 | 0.8571 | 0.8485 | 0.7368 | 0.7887 | 0.8921 | 0.8548 | 0.8311 | 0.8404 | decreasing_not_converged |
| FF_softsign_LR0.1_EP500 | Softsign | 0.1 | 500 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.8936 | 0.8612 | 0.8254 | 0.8381 | converged |
| FF_softsign_LR0.5_EP100 | Softsign | 0.5 | 100 | 0.8571 | 0.8710 | 0.7105 | 0.7826 | 0.8936 | 0.8612 | 0.8254 | 0.8381 | decreasing_not_converged |
| FF_softsign_LR0.5_EP300 | Softsign | 0.5 | 300 | 0.8667 | 0.8750 | 0.7368 | 0.8000 | 0.9000 | 0.8690 | 0.8386 | 0.8500 | converged |
| FF_softsign_LR0.5_EP500 | Softsign | 0.5 | 500 | 0.8667 | 0.8750 | 0.7368 | 0.8000 | 0.9000 | 0.8690 | 0.8386 | 0.8500 | converged |

---

## 5. Saved Extended Evaluation Files (`model_experiments/extended_evaluation/`)
- `final_models_extended_evaluation.json`
- `final_test_comparison_table.csv`
- `knn_val_20_configs_extended.csv`
- `knn_cv_100_fold_evals_extended.csv`
- `knn_cv_20_configs_extended.csv`
- `feedforward_84_configs_extended.csv`
- `baseline_summary_72_evals_extended.csv`
- `extended_evaluation_report.md`
