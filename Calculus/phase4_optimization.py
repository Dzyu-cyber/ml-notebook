# ============================================================
# PHASE 4: OPTIMIZATION BASICS & GRADIENT DESCENT
# ============================================================
import numpy as np

# Set seed for predictable synthetic data generation
np.random.seed(42)

print("=" * 60)
print("1. OPTIMIZING A SIMPLE QUADRATIC FUNCTION")
print("=" * 60)

# Goal: Find the minimum of f(x) = x^2 - 4x + 5 (Analytical minimum is at x = 2)
def loss_fn(x):
    return x**2 - 4*x + 5

def get_gradient(x):
    # Analytical derivative: df/dx = 2x - 4
    return 2*x - 4

# Hyperparameters
x_param = 10.0  # Bad starting guess
learning_rate = 0.1
epochs = 20

print(f"Starting Position: x = {x_param}, Initial Loss = {loss_fn(x_param)}")

for epoch in range(epochs):
    grad = get_gradient(x_param)
    # Core update rule: parameter = parameter - (learning_rate * gradient)
    x_param = x_param - (learning_rate * grad)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d} | Current x: {x_param:8.4f} | Current Loss: {loss_fn(x_param):8.4f}")

print(f"Final Optimized Parameter x: {x_param:.4f} (Target Answer: 2.0)")


print("\n" + "=" * 60)
print("2. GRADIENT DESCENT FOR LINEAR REGRESSION")
print("=" * 60)

# Generate synthetic linear data: Y = 2.5 * X + 1.0 + some random Gaussian noise
X_data = np.random.rand(100)
Y_data = 2.5 * X_data + 1.0 + np.random.normal(0, 0.1, 100)

# Goal: Learn the weight (w) and bias (b) parameters from raw data points
w = 0.0  # Starting weight guess
b = 0.0  # Starting bias guess

lr_reg = 0.2
iterations = 500
m = float(len(X_data))  # Number of data points

for i in range(iterations):
    # Forward evaluation pass: calculate current model predictions
    Y_pred = (w * X_data) + b
    
    # Calculate Mean Squared Error (MSE) Cost
    mse_cost = (1 / m) * np.sum((Y_data - Y_pred) ** 2)
    
    # Calculate exact partial derivatives of Mean Squared Error with respect to w and b
    dw = (-2 / m) * np.sum(X_data * (Y_data - Y_pred))
    db = (-2 / m) * np.sum(Y_data - Y_pred)
    
    # Update parameters simultaneously via gradient descent equation
    w = w - (lr_reg * dw)
    b = b - (lr_reg * db)
    
    if (i + 1) % 100 == 0:
        print(f"Iteration {i+1:3d} | Current Cost: {mse_cost:8.5f} | Learned w: {w:.4f}, b: {b:.4f}")

print(f"\nFinal Optimized Parameters -> weight (w): {w:.4f} (True: 2.5) | bias (b): {b:.4f} (True: 1.0)")
print("=" * 60)