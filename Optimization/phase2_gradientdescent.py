# ============================================================
# PHASE 2: GRADIENT DESCENT FROM SCRATCH
# ============================================================
import numpy as np

# Set seed for reproducible linear data generation
np.random.seed(42)

print("=" * 60)
print("1. QUADRATIC OPTIMIZATION")
print("=" * 60)

# Goal: Minimize the non-symmetric bowl f(x) = 3x^2 - 12x + 4
# True analytical minimum is at x = 2.0
def quadratic_loss(x):
    return 3 * x**2 - 12 * x + 4

def quadratic_gradient(x):
    # Derivative rule: df/dx = 6x - 12
    return 6 * x - 12

# Initialize variables
x_param = -5.0  # Highly inaccurate starting guess
lr_quad = 0.05
epochs_quad = 30

print(f"Starting Position: x = {x_param:.4f} | Initial Loss: {quadratic_loss(x_param):.4f}")

for epoch in range(epochs_quad):
    grad = quadratic_gradient(x_param)
    # Core update: x = x - (learning_rate * gradient)
    x_param = x_param - (lr_quad * grad)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d} | Current x: {x_param:8.4f} | Loss: {quadratic_loss(x_param):8.4f}")

print(f"Final Optimized x: {x_param:.4f} (Target Answer: 2.0)")


print("\n" + "=" * 60)
print("2. LINEAR REGRESSION GRADIENT DESCENT")
print("=" * 60)

# Generate 200 synthetic data points: Y = 4.5 * X + 1.2 + Noise
X_data = 2 * np.random.rand(200)
Y_data = 4.5 * X_data + 1.2 + np.random.normal(0, 0.15, 200)

# Initialize model parameters (Weight slope & Bias intercept)
w = 0.0
b = 0.0

lr_linear = 0.1
epochs_linear = 400
N = float(len(X_data))

print(f"Initial State: w = {w}, b = {b}")

for epoch in range(epochs_linear):
    # Forward Pass: Predict values
    Y_pred = (w * X_data) + b
    
    # Calculate current Mean Squared Error
    mse_cost = np.mean((Y_data - Y_pred) ** 2)
    
    # Backward Pass: Calculate partial derivatives
    # dJ/dw = (-2/N) * sum( X * (Y_true - Y_pred) )
    dw = (-2 / N) * np.sum(X_data * (Y_data - Y_pred))
    # dJ/db = (-2/N) * sum( Y_true - Y_pred )
    db = (-2 / N) * np.sum(Y_data - Y_pred)
    
    # Simultaneous update step
    w = w - (lr_linear * dw)
    b = b - (lr_linear * db)
    
    # Track progress and convergence
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1:3d} | Current MSE Loss: {mse_cost:8.5f} | Learned w: {w:.4f} | b: {b:.4f}")

print(f"\nFinal Learned weights -> w: {w:.4f} (True: 4.5) | b: {b:.4f} (True: 1.2)")
print("=" * 60)