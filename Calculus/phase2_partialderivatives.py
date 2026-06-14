# ============================================================
# PHASE 2: PARTIAL DERIVATIVES AND SURFACE GRADIENTS
# ============================================================
import numpy as np

print("=" * 60)
print("1. MULTIVARIABLE GRADIENT ENGINE")
print("=" * 60)

# Define a 3D function (Paraboloid Bowl): f(x, y) = x^2 + y^2
# Analytical partials: df/dx = 2x,  df/dy = 2y
def loss_surface(x, y):
    return x**2 + y**2

def compute_partials(func, x, y, h=1e-5):
    """Calculates numerical partial derivatives at coordinate (x, y)"""
    # Isolate x change, keep y locked completely constant
    df_dx = (func(x + h, y) - func(x, y)) / h
    
    # Isolate y change, keep x locked completely constant
    df_dy = (func(x, y + h) - func(x, y)) / h
    
    return np.array([df_dx, df_dy])

# Evaluate the gradient compass at a specific point on the hill
current_x, current_y = 3.0, -2.0
gradient = compute_partials(loss_surface, current_x, current_y)

print(f"Standing at Position Coordinate: (x = {current_x}, y = {current_y})")
print(f"Surface Height (Loss Value)    : {loss_surface(current_x, current_y)}")
print(f"Calculated Gradient Vector ∇f  : [{gradient[0]:.4f}, {gradient[1]:.4f}]")
print(f"True Analytical Partials [2x,2y]: [{2*current_x:.1f}, {2*current_y:.1f}]")


print("\n" + "=" * 60)
print("2. MAPPING THE 3D LANDSCAPE SURFACE")
print("=" * 60)

# Generate a small 3x3 coordinate grid system to sample the surface topology
x_coords = np.array([-1.0, 0.0, 1.0])
y_coords = np.array([-1.0, 0.0, 1.0])

print("Sampling Local Surface Topology Heights:")
for x in x_coords:
    for y in y_coords:
        height = loss_surface(x, y)
        grad = compute_partials(loss_surface, x, y)
        print(f"Grid Coordinate: (x={x:4.1f}, y={y:4.1f}) -> Height: {height:3.1f} -> Gradient Step Direction: [{grad[0]:4.1f}, {grad[1]:4.1f}]")

print("\n" + "=" * 60)
print("PHASE 2 COMPLETE")
print("=" * 60)