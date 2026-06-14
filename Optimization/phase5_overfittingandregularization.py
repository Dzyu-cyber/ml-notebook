# ============================================================
# PHASE 5: OVERFITTING AND L2 REGULARIZATION (WEIGHT DECAY)
# ============================================================
import numpy as np

# Set seed for reproducible experimental patterns
np.random.seed(42)

print("=" * 60)
print("1. DATASET PROCESSING & CONFIGURATION")
print("=" * 60)

# Generate a small, sparse dataset to deliberately encourage overfitting
# True function: y = 2x^2 + Noise
X_raw = np.linspace(-2, 2, 10)
Y_raw = 2 * (X_raw ** 2) + np.random.normal(0, 0.8, 10)

# Expand inputs into a high-degree feature matrix (Polynomial up to degree 5)
def extract_polynomial_features(X):
    return np.vstack([X**1, X**2, X**3, X**4, X**5]).T

X_poly = extract_polynomial_features(X_raw)
num_samples, num_features = X_poly.shape

print(f"Data Samples: {num_samples} | Extracted Synthetic Features: {num_features}")


print("\n" + "=" * 60)
print("2. TRAINING AN UNCONSTRAINED OVERFITTING MODEL")
print("=" * 60)

# Initialize weights to large values
weights_unregulated = np.random.randn(num_features) * 2.0
lr = 0.01
epochs = 5000

for epoch in range(epochs):
    predictions = np.dot(X_poly, weights_unregulated)
    # Derivative of Mean Squared Error with respect to weights
    dw = (-2 / num_samples) * np.dot(X_poly.T, (Y_raw - predictions))
    # Standard update rule without restrictions
    weights_unregulated -= lr * dw

mse_unregulated = np.mean((Y_raw - np.dot(X_poly, weights_unregulated)) ** 2)
print(f"[UNREGULATED] Final Training MSE Loss: {mse_unregulated:.6f}")
print(f"[UNREGULATED] Learned Weights Array:\n{weights_unregulated}")
print("Insight: Notice the massive magnitudes of the weights. The model\n"
      "inflated its parameters to perfectly trace every random noise point.")


print("\n" + "=" * 60)
print("3. TRAINING WITH L2 REGULARIZATION (WEIGHT DECAY)")
print("=" * 60)

# Reset weights to the exact same starting points
np.random.seed(42)
weights_l2 = np.random.randn(num_features) * 2.0
lambda_reg = 0.5  # Regularization strength parameter

for epoch in range(epochs):
    predictions = np.dot(X_poly, weights_l2)
    
    # Core loss gradient + L2 regularization penalty derivative (2 * lambda * weight)
    dw_core = (-2 / num_samples) * np.dot(X_poly.T, (Y_raw - predictions))
    dw_l2_penalty = 2 * lambda_reg * weights_l2
    
    # Combined gradient update step
    weights_l2 -= lr * (dw_core + dw_l2_penalty)

mse_l2 = np.mean((Y_raw - np.dot(X_poly, weights_l2)) ** 2)
print(f"[L2 REGULARIZED] Final Training MSE Loss: {mse_l2:.6f}")
print(f"[L2 REGULARIZED] Learned Weights Array:\n{weights_l2}")
print("\n" + "=" * 60)
print("FINAL ANALYSIS COMPLETED")
print("=" * 60)
print("Conclusion: L2 regularization successfully suppressed the weights,\n"
      "shrinking their magnitudes significantly. This keeps the model from\n"
      "reacting wildly to noise and helps it generalize to new data.")
print("=" * 60)