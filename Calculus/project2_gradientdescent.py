# ============================================================
# PROJECT 2: GRADIENT DESCENT ENGINE (NUMPY ONLY)
# ============================================================
import numpy as np

# Set random seed for clean data generation
np.random.seed(42)

print("\n" + "=" * 70)
print("PROJECT 2: OPTIMIZING LINEAR REGRESSION VIA GRADIENT DESCENT")
print("=" * 70)

# 1. Generate Synthetic Feature Data
# Target Equation: y = 3.5 * x + 2.0 (Plus normal Gaussian variance noise)
X_features = np.random.rand(150)
Y_targets = 3.5 * X_features + 2.0 + np.random.normal(0, 0.08, 150)

# 2. Initialize Parameters to Optimize
weight = 0.0  # Initial weight slope guess
bias = 0.0    # Initial bias intercept guess

# 3. Define Optimization Hyperparameters
learning_rate = 0.1
epochs = 400
num_samples = float(len(X_features))

print(f"Initial Starting State -> Weight Guess: {weight} | Bias Guess: {bias}")
print("-" * 50)

# 4. Optimization Core Loop
for epoch in range(epochs):
    # Forward Pass: Predict current linear outputs
    y_predictions = (weight * X_features) + bias
    
    # Cost Evaluation: Compute Mean Squared Error (MSE)
    # Formula: MSE = (1/N) * sum( (y_true - y_pred)^2 )
    current_mse_loss = (1 / num_samples) * np.sum((Y_targets - y_predictions) ** 2)
    
    # Backward Pass: Calculate Exact Analytical Partial Derivatives
    # dLoss/dWeight = (-2/N) * sum( X * (y_true - y_pred) )
    d_weight = (-2 / num_samples) * np.sum(X_features * (Y_targets - y_predictions))
    
    # dLoss/dBias = (-2/N) * sum( y_true - y_pred )
    d_bias = (-2 / num_samples) * np.sum(Y_targets - y_predictions)
    
    # Parameter Optimization Update: Move counter to the directional gradient ascent path
    # Formula: parameter = parameter - (learning_rate * gradient)
    weight = weight - (learning_rate * d_weight)
    bias = bias - (learning_rate * d_bias)
    
    # Track optimization milestones
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1:3d} | Current Cost: {current_mse_loss:.6f} | Weight: {weight:.4f} | Bias: {bias:.4f}")

print("-" * 50)
print("OPTIMIZATION TRAINING CONCLUDED")
print(f"Target Parameters -> Weight: 3.5000 | Bias: 2.0000")
print(f"Learned Parameters -> Weight: {weight:.4f} | Bias: {bias:.4f}")
print("=" * 70)