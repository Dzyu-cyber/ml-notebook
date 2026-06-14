# ============================================================
# PHASE 4: MODERN OPTIMIZERS FROM SCRATCH
# ============================================================
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Generate synthetic data: Y = 2.0 * X + 1.0 + Noise
X_data = np.random.rand(500)
Y_data = 2.0 * X_data + 1.0 + np.random.normal(0, 0.05, 500)
N = float(len(X_data))

# Hyperparameters
learning_rate = 0.05
epochs = 50

print("=" * 60)
print("1. SGD WITH MOMENTUM OPTIMIZER")
print("=" * 60)

# Initialize parameters and velocity track vectors to zero
w_mom, b_mom = 0.0, 0.0
v_dw, v_db = 0.0, 0.0
beta_mom = 0.9  # Momentum coefficient

for epoch in range(epochs):
    # Forward evaluation
    Y_pred = (w_mom * X_data) + b_mom
    
    # Calculate gradients
    dw = (-2 / N) * np.sum(X_data * (Y_data - Y_pred))
    db = (-2 / N) * np.sum(Y_data - Y_pred)
    
    # Update rolling velocities: v = beta * v + (1 - beta) * grad
    v_dw = beta_mom * v_dw + (1 - beta_mom) * dw
    v_db = beta_mom * v_db + (1 - beta_mom) * db
    
    # Apply parameter updates using velocity vector instead of raw gradient
    w_mom -= learning_rate * v_dw
    b_mom -= learning_rate * v_db

loss_mom = np.mean(((w_mom * X_data + b_mom) - Y_data) ** 2)
print(f"[MOMENTUM] Final Weights -> w: {w_mom:.4f} | b: {b_mom:.4f} | Final Loss: {loss_mom:.6f}")


print("\n" + "=" * 60)
print("2. ADAM OPTIMIZER")
print("=" * 60)

# Initialize parameters and moment track vectors to zero
w_adam, b_adam = 0.0, 0.0
m_dw, m_db = 0.0, 0.0  # First moment (Momentum track)
v_dw, v_db = 0.0, 0.0  # Second moment (RMSProp track)

# Adam Hyperparameters
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8

for epoch in range(1, epochs + 1):
    # Forward evaluation
    Y_pred = (w_adam * X_data) + b_adam
    
    # Calculate gradients
    dw = (-2 / N) * np.sum(X_data * (Y_data - Y_pred))
    db = (-2 / N) * np.sum(Y_data - Y_pred)
    
    # Update first moments (mean of gradients)
    m_dw = beta1 * m_dw + (1 - beta1) * dw
    m_db = beta1 * m_db + (1 - beta1) * db
    
    # Update second moments (variance of gradients)
    v_dw = beta2 * v_dw + (1 - beta2) * (dw ** 2)
    v_db = beta2 * v_db + (1 - beta2) * (db ** 2)
    
    # Apply bias correction steps to account for zero-initialization drag
    m_dw_corrected = m_dw / (1 - beta1 ** epoch)
    m_db_corrected = m_db / (1 - beta1 ** epoch)
    v_dw_corrected = v_dw / (1 - beta2 ** epoch)
    v_db_corrected = v_db / (1 - beta2 ** epoch)
    
    # Apply adaptive updates to weights and biases simultaneously
    w_adam -= learning_rate * m_dw_corrected / (np.sqrt(v_dw_corrected) + epsilon)
    b_adam -= learning_rate * m_db_corrected / (np.sqrt(v_db_corrected) + epsilon)

loss_adam = np.mean(((w_adam * X_data + b_adam) - Y_data) ** 2)
print(f"[ADAM]     Final Weights -> w: {w_adam:.4f} | b: {b_adam:.4f} | Final Loss: {loss_adam:.6f}")
print("=" * 60)
print("Conclusion: Notice how after only 50 short epochs, the Adam optimizer\n"
      "reached a lower loss value and got much closer to the target values (w=2.0, b=1.0)\n"
      "than Momentum because it dynamically scaled the learning rate for each parameter.")
print("=" * 60)