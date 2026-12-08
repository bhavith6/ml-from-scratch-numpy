import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. Load & Clean Data
df = pd.read_csv("data.csv")
df = df.drop(["id", "Unnamed: 32"], axis=1)
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

y = df["diagnosis"].to_numpy()
X = df.drop(columns=["diagnosis"]).to_numpy()

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)
# 3. Leak-Free Standardization
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8
X_train_scaled = (X_train - mean) / std
X_val_scaled = (X_val - mean) / std
X_test_scaled = (X_test - mean) / std

# 4. Pure NumPy Distance Functions
def euclidean_distance(X_test, X_train):
    test_sq = np.sum(X_test ** 2, axis=1, keepdims=True)
    train_sq = np.sum(X_train ** 2, axis=1)
    dists_sq = test_sq + train_sq - 2.0 * (X_test @ X_train.T)
    return np.sqrt(np.maximum(dists_sq, 0.0))


def manhattan_distance(X_test, X_train):
    return np.sum(np.abs(X_test[:, None, :] - X_train[None, :, :]), axis=2)


def cosine_distance(X_test, X_train, eps=1e-12):
    test_norm = X_test / (np.linalg.norm(X_test, axis=1, keepdims=True) + eps)
    train_norm = X_train / (np.linalg.norm(X_train, axis=1, keepdims=True) + eps)
    return 1.0 - (test_norm @ train_norm.T)


# 5. Pure NumPy k-NN (Hard Labels + Probabilities)
def knn_predict_proba(X_train, y_train, X_test, k=3, metric="euclidean", weights="uniform", eps=1e-12):
    if metric == "euclidean":
        dists = euclidean_distance(X_test, X_train)
    elif metric == "manhattan":
        dists = manhattan_distance(X_test, X_train)
    elif metric == "cosine":
        dists = cosine_distance(X_test, X_train, eps)
    else:
        raise ValueError("metric must be 'euclidean', 'manhattan', or 'cosine'")

    k_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
    k_dists = np.take_along_axis(dists, k_idx, axis=1)
    w = np.ones_like(k_dists) if weights == "uniform" else 1.0 / (k_dists + eps)

    k_labels = y_train[k_idx]
    return np.sum(w * (k_labels == 1), axis=1) / np.sum(w, axis=1)


def knn_predict(X_train, y_train, X_test, k=3, metric="euclidean", weights="uniform", threshold=0.5, eps=1e-12):
    probs = knn_predict_proba(X_train, y_train, X_test, k=k, metric=metric, weights=weights, eps=eps)
    return (probs >= threshold).astype(int)


def get_metrics(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    acc = np.mean(y_pred == y_true)
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    return tp, fp, fn, tn, acc, prec, rec


# 6. Hyperparameter Search on X_val_scaled
k_values = list(range(1, 32, 2))
metrics = ["euclidean", "manhattan", "cosine"]
weight_modes = ["uniform", "distance"]

overall_best_acc = -1.0
overall_best_params = None

for metric in metrics:
    metric_best_acc = -1.0
    metric_best_params = None

    for w_mode in weight_modes:
        for k in k_values:
            preds = knn_predict(
                X_train_scaled, y_train, X_val_scaled,
                k=k, metric=metric, weights=w_mode
            )
            acc = np.mean(preds == y_val)

            if acc > metric_best_acc:
                metric_best_acc = acc
                metric_best_params = (k, w_mode)

    print(f"{metric:10s} | Best Val Acc: {metric_best_acc:.4f} | at k={metric_best_params[0]}, weights={metric_best_params[1]}")
    if metric_best_acc > overall_best_acc:
        overall_best_acc = metric_best_acc
        overall_best_params = (metric_best_params[0], metric, metric_best_params[1])

best_k, best_metric, best_weight = overall_best_params
print(f"\nOverall Winner -> {best_metric}, k={best_k}, weights={best_weight}")

# 7. Baseline Test Evaluation & sklearn Verification
test_probs = knn_predict_proba(
    X_train_scaled, y_train, X_test_scaled,
    k=best_k, metric=best_metric, weights=best_weight
)
base_preds = (test_probs >= 0.50).astype(int)
base_stats = get_metrics(y_test, base_preds)

sk_knn = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric, weights=best_weight)
sk_knn.fit(X_train_scaled, y_train)
sk_preds = sk_knn.predict(X_test_scaled)
print(f"sklearn Exact Match (Default 0.50): {np.mean(base_preds == sk_preds) * 100:.2f}%")

# ==============================================================================
# 8. EXPERIMENT 1: CURSE OF DIMENSIONALITY (NOISE INJECTION)
# ==============================================================================
rng = np.random.default_rng(42)
noise_dims = [0, 20, 50, 100, 200, 500, 1000, 2000]
noise_accs = []
for n_noise in noise_dims:
    if n_noise == 0:
        preds = knn_predict(X_train_scaled, y_train, X_test_scaled, k=best_k, metric=best_metric, weights=best_weight)
        noise_accs.append(np.mean(preds == y_test))
    else:
        # Average over 15 random noise draws to remove luck
        seed_accs = []
        for _ in range(15):
            tr_noise = rng.standard_normal((X_train_scaled.shape[0], n_noise))
            te_noise = rng.standard_normal((X_test_scaled.shape[0], n_noise))
            X_tr_n = np.hstack([X_train_scaled, tr_noise])
            X_te_n = np.hstack([X_test_scaled, te_noise])
            preds = knn_predict(X_tr_n, y_train, X_te_n, k=best_k, metric=best_metric, weights=best_weight)
            seed_accs.append(np.mean(preds == y_test))
        noise_accs.append(np.mean(seed_accs))

# ==============================================================================
# 9. EXPERIMENT 2: BIAS-VARIANCE CURVE (k = 1 to 51)
# ==============================================================================
k_range = list(range(1, 52, 2))
train_accs = []
val_accs = []

for k in k_range:
    tr_preds = knn_predict(
        X_train_scaled, y_train, X_train_scaled,
        k=k, metric=best_metric, weights=best_weight
    )
    va_preds = knn_predict(
        X_train_scaled, y_train, X_val_scaled,
        k=k, metric=best_metric, weights=best_weight
    )
    train_accs.append(np.mean(tr_preds == y_train))
    val_accs.append(np.mean(va_preds == y_val))

# Prepare side-by-side plots (displayed at the end)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(noise_dims, noise_accs, marker="o", color="crimson")
axes[0].set_title(f"Curse of Dimensionality ({best_metric}, k={best_k})")
axes[0].set_xlabel("Number of Random Noise Features Added")
axes[0].set_ylabel("Test Accuracy")
axes[0].grid(True, alpha=0.3)

axes[1].plot(k_range, train_accs, marker="o", label="Train Acc")
axes[1].plot(k_range, val_accs, marker="s", label="Val Acc")
axes[1].axvline(best_k, color="gray", linestyle="--", label=f"best_k={best_k}")
axes[1].set_title(f"Bias-Variance Tradeoff ({best_metric}, {best_weight})")
axes[1].set_xlabel("k (Number of Neighbors)")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

# ==============================================================================
# 10. FINAL STAGE: SAFETY THRESHOLD TUNING (MINIMIZING FALSE NEGATIVES)
# ==============================================================================
val_probs = knn_predict_proba(
    X_train_scaled, y_train, X_val_scaled,
    k=best_k, metric=best_metric, weights=best_weight
)

safe_thresh = 0.50
for thresh in np.arange(0.50, 0.04, -0.05):
    val_preds = (val_probs >= thresh).astype(int)
    _, _, val_fn, _, _, _, _ = get_metrics(y_val, val_preds)
    if val_fn == 0:
        safe_thresh = round(float(thresh), 2)
        break

safe_preds = (test_probs >= safe_thresh).astype(int)
safe_stats = get_metrics(y_test, safe_preds)

print("\n" + "=" * 72)
print("FINAL TEST SET COMPARISON: DEFAULT (0.50) vs. SAFETY-TUNED THRESHOLD")
print("=" * 72)
print(f"{'Model':22s} | {'TP':>3s} | {'FP':>3s} | {'FN':>3s} | {'TN':>3s} | {'Acc':>6s} | {'Prec':>6s} | {'Recall':>6s}")
print("-" * 72)

for label, (tp, fp, fn, tn, acc, prec, rec) in [
    ("Default (t=0.50)", base_stats),
    (f"Safe    (t={safe_thresh:.2f})", safe_stats),
]:
    print(f"{label:22s} | {tp:3d} | {fp:3d} | {fn:3d} | {tn:3d} | {acc:.4f} | {prec:.4f} | {rec:.4f}")

# Show both experiment plots
plt.savefig("experiments.png", dpi=150, bbox_inches="tight")
plt.show()