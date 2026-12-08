# k-NN Classifier from Scratch (Pure NumPy)

A fully vectorized **k-Nearest Neighbors (k-NN)** classifier implemented from scratch in pure NumPy—no `scikit-learn` used for modeling, distance computation, or prediction. Built and benchmarked on the **Breast Cancer Wisconsin (Diagnostic)** dataset, achieving a **100.00% exact prediction match** against `sklearn.neighbors.KNeighborsClassifier`.

---

## Key Engineering Highlights
- **Zero-Loop Vectorization:** Computes pairwise **Euclidean**, **Manhattan**, and **Cosine** distance matrices using NumPy broadcasting and matrix multiplication.
- **Efficient Neighbor Selection:** Uses `np.argpartition` for $O(N)$ top-$k$ selection instead of a full $O(N \log N)$ sort.
- **Leak-Free Pipeline:** Stratified 60/20/20 (`Train / Val / Test`) split with Z-score standardization fitted strictly on `X_train`.
- **Medical Risk Mitigation (Threshold Tuning):** Outputs class probabilities (`knn_predict_proba`) and tunes the decision threshold on `X_val` to prioritize Recall and minimize False Negatives (missed malignant tumors).
- **Stress Testing:** Includes empirical analysis of the **Curse of Dimensionality** (Gaussian noise injection) and the **Bias-Variance Tradeoff** ($k = 1 \rightarrow 51$).

---

## Validation & Benchmark Results

### 1. Hyperparameter Search (Validation Set)
Grid search across `k ∈ [1, 3, ..., 31]`, 3 distance metrics, and 2 weighting schemes (`uniform`, `distance`):

| Distance Metric | Best Val Accuracy | Best `k` | Weights |
| :--- | :---: | :---: | :---: |
| Euclidean | `0.9561` | 1 | `uniform` |
| Manhattan | `0.9561` | 1 | `uniform` |
| **Cosine (Winner)** | **`0.9825`** | **17** | **`uniform`** |

- **`scikit-learn` Verification (Test Set, `t = 0.50`):** `100.00%` exact prediction match.

### 2. Safety-Tuned Thresholding (Recall Optimization)
In cancer screening, a **False Negative** (classifying a malignant tumor as benign) is far more costly than a **False Positive**. Rather than relying on the default `0.50` cutoff, the pipeline tunes the probability threshold on `X_val` to target `FN == 0`, significantly boosting Recall on unseen test data while quantifying the Precision-Recall tradeoff.

---

## Stress-Test Experiments

![k-NN Stress-Test Experiments](experiments.png)

1. **Curse of Dimensionality (Noise Injection):** Appends random Gaussian noise features to the 30 real tumor features. Because k-NN weights all dimensions equally, high-dimensional noise dilutes pairwise distances and degrades test accuracy.
2. **Bias-Variance Tradeoff ($k = 1 \rightarrow 51$):**
   - **Low $k$ ($k = 1$):** `100%` train accuracy (memorization / high variance).
   - **Optimal $k$:** Validation accuracy peaks where local noise is averaged out without losing boundary structure.
   - **High $k$ ($k \rightarrow 51$):** Both train and validation accuracy decline as the decision boundary oversmooths (high bias).

---

## Project Structure
```text
knn-from-scratch-numpy/
├── brestcancerknn.py    # Pure NumPy k-NN, threshold tuning, and experiments
├── data.csv             # Breast Cancer Wisconsin (Diagnostic) dataset
├── experiments.png      # Generated stress-test plots
├── requirements.txt     # Project dependencies
└── README.md