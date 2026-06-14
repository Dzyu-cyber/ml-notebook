# ============================================================
# PHASE 3: BATCH, SGD, AND MINI-BATCH GRADIENT DESCENT
# ============================================================
import numpy as np

# Establish a random seed for experimental consistency
np.random.seed(42)

# Generate synthetic linear data: Y = 3.0 * X + 1.5 + Noise
X_data = np.random.rand(1000)
Y_data = 3.0 * X_data + 1.5 + np.random.normal(0, 0.1, 1000)

learning_rate = 0.05
epochs = 10
N = float(len(X_data))

print("=" * 60)
print("RUNNING GRADIENT DESCENT COMPARISON TEST")
print("=" * 60)

# ------------------------------------------------------------
# 1. BATCH GRADIENT DESCENT
# ------------------------------------------------------------
w_batch, b_batch = 0.0, 0.0
for epoch in range(epochs):
    Y_pred = (w_batch * X_data) + b_batch
    dw = (-2 / N) * np.sum(X_data * (Y_data - Y_pred))
    db = (-2 / N) * np.sum(Y_data - Y_pred)
    
    # Single global parameter update per epoch
    w_batch -= learning_rate * dw
    b_batch -= learning_rate * db

loss_batch = np.mean(((w_batch * X_data + b_batch) - Y_data) ** 2)
print(f"[BATCH GD]     Final weights -> w: {w_batch:.4f} | b: {b_batch:.4f} | Final MSE Loss: {loss_batch:.6f}")


# ------------------------------------------------------------
# 2. STOCHASTIC GRADIENT DESCENT (SGD)
# ------------------------------------------------------------
w_sgd, b_sgd = 0.0, 0.0
for epoch in range(epochs):
    # Shuffle indices each epoch to ensure random item sequencing
    shuffled_indices = np.random.permutation(int(N))
    for idx in shuffled_indices:
        xi = X_data[idx]
        yi = Y_data[idx]
        
        # Calculate local gradient for this one sample
        y_pred_i = (w_sgd * xi) + b_sgd
        dw = -2 * xi * (yi - y_pred_i)
        db = -2 * (yi - y_pred_i)
        
        # Update parameters immediately (1000 updates per epoch!)
        w_sgd -= learning_rate * dw
        b_sgd -= learning_rate * db

loss_sgd = np.mean(((w_sgd * X_data + b_sgd) - Y_data) ** 2)
print(f"[STOCHASTIC]   Final weights -> w: {w_sgd:.4f} | b: {b_sgd:.4f} | Final MSE Loss: {loss_sgd:.6f}")


# ------------------------------------------------------------
# 3. MINI-BATCH GRADIENT DESCENT
# ------------------------------------------------------------
w_mini, b_mini = 0.0, 0.0
batch_size = 32

for epoch in range(epochs):
    indices = np.random.permutation(int(N))
    X_shuffled = X_data[indices]
    Y_shuffled = Y_data[indices]
    
    # Step through the dataset in fragments of size 32
    for i in range(0, int(N), batch_size):
        X_batch = X_shuffled[i : i + batch_size]
        Y_batch = Y_shuffled[i : i + batch_size]
        n_b = float(len(X_batch))
        
        Y_pred_batch = (w_mini * X_batch) + b_mini
        dw = (-2 / n_b) * np.sum(X_batch * (Y_batch - Y_pred_batch))
        db = (-2 / n_b) * np.sum(Y_batch - Y_pred_batch)
        
        # Update parameters based on batch average
        w_mini -= learning_rate * dw
        b_mini -= learning_rate * db

loss_mini = np.mean(((w_mini * X_data + b_mini) - Y_data) ** 2)
print(f"[MINI-BATCH]   Final weights -> w: {w_mini:.4f} | b: {b_mini:.4f} | Final MSE Loss: {loss_mini:.6f}")
print("=" * 60)
print("Conclusion: Notice that over only 10 epochs, SGD and Mini-Batch\n"
      "converged much closer to the target values (w=3.0, b=1.5) than Batch GD\n"
      "because they updated parameters multiple times per epoch.")
print("=" * 60)