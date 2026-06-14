# ============================================================
# PROJECT 1: DERIVATIVE & GRADIENT NOTEBOOK WORKSPACE
# ============================================================
import numpy as np

print("=" * 70)
print("PROJECT 1: VERTICAL DERIVATIVE & GRADIENT ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. Single Variable Derivative
# ------------------------------------------------------------
print("\n--- 1. Single Variable Optimization (f(x) = x^3) ---")
# Analytical Rule: d/dx(x^3) = 3 * x^2

def single_func(x):
    return x**3

def get_single_derivative(x, h=1e-5):
    # Finite difference formula: rise / run
    return (single_func(x + h) - single_func(x)) / h

x_test = 3.0
numerical_dx = get_single_derivative(x_test)
analytical_dx = 3 * (x_test**2)

print(f"Evaluating Point x       : {x_test}")
print(f"Numerical Approximation  : {numerical_dx:.6f}")
print(f"Analytical Power Rule    : {analytical_dx:.6f}")


# ------------------------------------------------------------
# 2. Multi-variable Partial Derivatives & Gradient Vector
# ------------------------------------------------------------
print("\n--- 2. Multi-variable Gradient Vector (f(x, y) = x^2 * y) ---")
# Analytical Rules:
# df/dx = 2 * x * y   (Treating y as a frozen constant value)
# df/dy = x^2         (Treating x as a frozen constant value)

def multi_func(x, y):
    return (x**2) * y

def compute_gradient_vector(x, y, h=1e-5):
    # Step out along x axis only, leave y static
    df_dx = (multi_func(x + h, y) - multi_func(x, y)) / h
    
    # Step out along y axis only, leave x static
    df_dy = (multi_func(x, y + h) - multi_func(x, y)) / h
    
    return np.array([df_dx, df_dy])

test_x, test_y = 2.0, 5.0
grad_vector = compute_gradient_vector(test_x, test_y)
true_df_dx = 2 * test_x * test_y
true_df_dy = test_x**2

print(f"Evaluating Vector Coordinate (x, y): ({test_x}, {test_y})")
print(f"Computed Gradient Vector ∇f         : [{grad_vector[0]:.4f}, {grad_vector[1]:.4f}]")
print(f"True Analytical Partials [2xy, x^2] : [{true_df_dx:.1f}, {true_df_dy:.1f}]")
print("Geometric Reality: This vector points toward the steepest path up the surface hill.")


# ------------------------------------------------------------
# 3. Chain Rule Verification
# ------------------------------------------------------------
print("\n--- 3. Chain Rule Application (y = sin(x^2)) ---")
# Let u = x^2     -> du/dx = 2x
# Let y = sin(u)   -> dy/du = cos(u)
# Global Pathway   -> dy/dx = dy/du * du/dx = cos(x^2) * 2x

def inner_g(x):
    return x**2

def outer_f(u):
    return np.sin(u)

x_input = 1.5

# Forward execution step
u_val = inner_g(x_input)
y_val = outer_f(u_val)

# Backward decomposition step via local rules
du_dx = 2 * x_input
dy_du = np.cos(u_val)

# Chain Rule multiplication
dy_dx_chained = dy_du * du_dx

# Global numerical validation check
h_step = 1e-5
global_numerical_dx = (outer_f(inner_g(x_input + h_step)) - outer_f(inner_g(x_input))) / h_step

print(f"Chained Math Result dy/dx : {dy_dx_chained:.6f}")
print(f"Global Numerical Check    : {global_numerical_dx:.6f}")
print(f"Calculations Converge?    : {np.isclose(dy_dx_chained, global_numerical_dx, atol=1e-4)}")
print("=" * 70)