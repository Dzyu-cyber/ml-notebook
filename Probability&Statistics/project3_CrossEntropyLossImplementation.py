# ============================================================
# PROJECT 3: MANUAL CROSS-ENTROPY LOSS IMPLEMENTATION
# ============================================================
import numpy as np

print("\n" + "=" * 60)
print("PROJECT 3: CROSS-ENTROPY LOSS ENGINES")
print("=" * 60)

# ------------------------------------------------------------
# 1. Binary Cross-Entropy Loss
# ------------------------------------------------------------
def binary_cross_entropy(y_true, y_pred):
    # Clip arrays to isolate calculations from -inf boundaries caused by log(0)
    y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    
    # Vectorized execution of the structural Binary Cross-Entropy equation
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss

# ------------------------------------------------------------
# 2. Categorical Cross-Entropy (Multi-class Setup)
# ------------------------------------------------------------
def categorical_cross_entropy(y_true_onehot, y_pred_distribution):
    y_pred_distribution = np.clip(y_pred_distribution, 1e-15, 1.0 - 1e-15)
    
    # Calculate sum of elements along actual structural categories, then average across batch rows
    loss = -np.mean(np.sum(y_true_onehot * np.log(y_pred_distribution), axis=1))
    return loss


# --- EVALUATION RUNS ---

# Case A: Binary classification check (e.g., Cat vs Dog)
y_true_bin = np.array([1, 0, 1, 0])
y_pred_bin = np.array([0.95, 0.02, 0.89, 0.12])  # High confidence, correct selections

bce_loss = binary_cross_entropy(y_true_bin, y_pred_bin)
print(f"Calculated Binary Cross-Entropy (BCE) Loss: {bce_loss:.6f}")


# Case B: Multi-Class classification check (One-Hot encoded representations)
# Indices represent: [Apple, Banana, Orange]
y_true_multi = np.array([
    [1, 0, 0],  # Item 1 is an Apple
    [0, 0, 1]   # Item 2 is an Orange
])

y_pred_multi = np.array([
    [0.85, 0.10, 0.05],  # Good prediction for Apple
    [0.15, 0.70, 0.15]   # Flawed prediction (Guessed Banana instead of Orange)
])

cce_loss = categorical_cross_entropy(y_true_multi, y_pred_multi)
print(f"Calculated Categorical Cross-Entropy (CCE) Loss: {cce_loss:.6f}")
print("=" * 60)