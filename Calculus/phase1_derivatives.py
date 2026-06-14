# ============================================================
# PHASE 1: DERIVATIVES AND NUMERICAL APPROXIMATION
# ============================================================
import numpy as np

print("=" * 60)
print("1. DERIVATIVE ENGINE (FINITE DIFFERENCES)")
print("=" * 60)

# Define a simple quadratic function: f(x) = x^2
# According to the power rule, its analytical derivative is f'(x) = 2x
def f(x):
    return x**2

def compute_derivative(func, x, h=1e-5):
    """Calculates the numerical derivative of a function at point x"""
    return (func(x + h) - func(x)) / h

# Evaluate the derivative at different locations along the curve
test_points = [-3.0, 0.0, 2.5]

for x_val in test_points:
    numerical_slope = compute_derivative(f, x_val)
    analytical_slope = 2 * x_val  # Exact calculus shortcut rule
    
    print(f"At x = {x_val:5.1f} | Numerical Slope: {numerical_slope:8.4f} | True Derivative: {analytical_slope:5.1f}")


print("\n" + "=" * 60)
print("2. DATASET GENERATION FOR VISUALIZATION/PLOTS")
print("=" * 60)

# Create an array of 10 points spanning from -5 to 5 to map out the curve
x_range = np.linspace(-5, 5, 10)
y_values = f(x_range)
slopes = np.array([compute_derivative(f, val) for val in x_range])

print("Calculated Coordinates for Local Graphing Framework:")
for x_coord, y_coord, slope_val in zip(x_range, y_values, slopes):
    print(f"Coordinate Point: ({x_coord:6.2f}, {y_coord:6.2f}) -> Local Instantaneous Slope: {slope_val:6.2f}")

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE")
print("=" * 60)