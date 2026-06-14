# ============================================================
# PHASE 3: THE CHAIN RULE & COMPUTATIONAL GRAPH SIMULATION
# ============================================================
import numpy as np

print("=" * 60)
print("1. CHAIN RULE COMPONENT ANALYSIS")
print("=" * 60)

# Setup a composite chain: x -> [ g(x) ] -> u -> [ f(u) ] -> y
# Inner step: u = g(x) = x^2 + 3   -->  du/dx = 2x
# Outer step: y = f(u) = u^3       -->  dy/du = 3(u^2)

def g(x):
    return x**2 + 3

def f(u):
    return u**3

# Analytical derivatives based on calculus rules
def get_du_dx(x):
    return 2 * x

def get_dy_du(u):
    return 3 * (u**2)

# Choose a starting input x
x_start = 2.0

# --- FORWARD PASS ---
u_intermediate = g(x_start)
y_final = f(u_intermediate)

# --- BACKWARD PASS (CHAIN RULE) ---
# Step 1: Local rate of change of outer function
dy_du = get_dy_du(u_intermediate)

# Step 2: Local rate of change of inner function
du_dx = get_du_dx(x_start)

# Step 3: Global rate of change via multiplication
dy_dx_chain = dy_du * du_dx


# --- NUMERICAL VERIFICATION ---
# Verify using our general finite difference approach across the full pipeline
h = 1e-5
y_perturbed = f(g(x_start + h))
dy_dx_numerical = (y_perturbed - y_final) / h

print(f"Input value x              : {x_start}")
print(f"Intermediate step value u  : {u_intermediate}")
print(f"Final output value y       : {y_final}")
print("-" * 40)
print(f"Local derivative dy/du     : {dy_du}")
print(f"Local derivative du/dx     : {du_dx}")
print(f"Combined Chain Rule dy/dx  : {dy_dx_chain}")
print(f"Numerical Global dy/dx     : {dy_dx_numerical:.4f}")
print(f"Calculation Match?         : {np.isclose(dy_dx_chain, dy_dx_numerical)}")

print("\n" + "=" * 60)
print("PHASE 3 COMPLETE")
print("=" * 60)