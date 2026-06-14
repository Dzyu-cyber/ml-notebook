# ============================================================
# PHASE 1: LOSS FUNCTIONS AND COGNITIVE BENCHMARKS
# ============================================================
import numpy as np

print("=" * 60)
print("1. MEAN SQUARED ERROR (MSE) ENGINE")
print("=" * 60)

def compute_mse(y_true, y_pred):
    """Calculates the mean squared error between arrays"""
    # Formula: (1/N) * sum((y_true - y_pred)^2)
    return np.mean((y_true - y_pred) ** 2)

# Mock Data: Actual House Prices vs Model Predictions (in hundreds of thousands)
true_prices = np.array([3.5, 2.0, 5.2, 4.1])
good_predictions = np.array([3.4, 2.1, 5.0, 4.3])
bad_predictions = np.array([1.2, 4.5, 2.1, 6.8])

mse_good = compute_mse(true_prices, good_predictions)
mse_bad = compute_mse(true_prices, bad_predictions)

print(f"True Baseline Targets   : {true_prices}")
print(f"MSE Cost (Good Model)   : {mse_good:.4f}")
print(f"MSE Cost (Bad Model)    : {mse_bad:.4f}")


print("\n" + "=" * 60)
print("2. BINARY CROSS-ENTROPY (BCE) ENGINE")
print("=" * 60)

def compute_binary_cross_entropy(y_true, y_pred):
    """Calculates cross entropy loss for binary distributions"""
    # Clip continuous predictions to protect against log(0) causing NaN errors
    y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    
    # Formula: -1/N * sum(y * log(p) + (1-y) * log(1-p))
    loss_vector = y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
    return -np.mean(loss_vector)

# Mock Data: 0 = Safe Transaction, 1 = Fraudulent Attempt
true_labels = np.array([1, 0, 0, 1])
confident_correct = np.array([0.98, 0.01, 0.05, 0.92])
confident_incorrect = np.array([0.02, 0.99, 0.88, 0.04])

bce_low = compute_binary_cross_entropy(true_labels, confident_correct)
bce_high = compute_binary_cross_entropy(true_labels, confident_incorrect)

print(f"True Target Labels      : {true_labels}")
print(f"BCE Loss (Accurate Run) : {bce_low:.4f}")
print(f"BCE Loss (Inaccurate Run): {bce_high:.4f}")

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE")
print("=" * 60)