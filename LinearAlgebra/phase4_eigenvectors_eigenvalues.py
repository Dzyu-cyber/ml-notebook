# ============================================================
# PHASE 4: EIGENVECTORS & EIGENVALUES
# ============================================================
#
# GOAL:
# Understand the mathematics behind PCA, stability, and transformations.
#
# Core Ideas:
#
# 1. Eigenvector Condition (Av = λv)
# 2. Eigenvalue Decomposition (Eigendecomposition)
# 3. Matrix Diagonalization (A = V * Λ * V^-1)
# 4. Eigenvector Space Visualization
#
# AI Relevance:
#
# - Principal Component Analysis (PCA Axis Identification)
# - Spectral Methods & Graph Neural Networks
# - Analyzing RNN Gradient Stability (Exploding/Vanishing Gradients)
# - Structural Data Transformations
#
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. EIGENVALUE DECOMPOSITION
# ============================================================
#
# NumPy:
#
# eigenvalues, eigenvectors = np.linalg.eig(A)
#
# NOTE: np.linalg.eig returns columns as eigenvectors.
# eigenvector[:, i] corresponds to eigenvalues[i].
#
# ============================================================

print("=" * 60)
print("EIGENVALUE DECOMPOSITION")
print("=" * 60)

# Define a transformation matrix A
A = np.array([
    [4, 2],
    [1, 3]
])

print("Transformation Matrix A:\n", A)

# Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)

print("\nComputed Eigenvalues (λ):")
print(eigenvalues)

print("\nComputed Eigenvectors (Columns of V):")
print(eigenvectors)


# ============================================================
# 2. VERIFYING THE CORE EQUATION (Av = λv)
# ============================================================
#
# For each pair, check if applying the matrix transformation A 
# yields the exact same result as multiplying by scalar λ.
#
# ============================================================

print("\n" + "=" * 60)
print("VERIFYING Av = λv")
print("=" * 60)

for i in range(len(eigenvalues)):
    lam = eigenvalues[i]
    v = eigenvectors[:, i]
    
    Av = A @ v
    lam_v = lam * v
    
    print(f"\n--- Testing Eigenpair {i+1} ---")
    print(f"λ = {lam}")
    print(f"v = {v}")
    print(f"Av   = {Av}")
    print(f"λ * v = {lam_v}")
    print(f"Matches? {np.allclose(Av, lam_v)}")


# ============================================================
# 3. DIAGONALIZATION RECONSTRUCTION
# ============================================================
#
# If A has independent eigenvectors, it can be decomposed into:
#
# A = V * diag(λ) * V^-1
#
# ============================================================

print("\n" + "=" * 60)
print("DIAGONALIZATION RECONSTRUCTION")
print("=" * 60)

V = eigenvectors
Lambda = np.diag(eigenvalues)
V_inv = np.linalg.inv(V)

# Reconstruct original matrix
A_reconstructed = V @ Lambda @ V_inv

print("Original Matrix A:\n", A)
print("\nReconstructed Matrix (V * Λ * V^-1):\n", A_reconstructed)
print("\nReconstruction Perfect?", np.allclose(A, A_reconstructed))


# ============================================================
# 4. EIGENVECTOR VISUALIZATION
# ============================================================
#
# Generates a plot showcasing how the original eigenvectors 
# stretch without shifting off their directional axis.
#
# ============================================================

print("\n" + "=" * 60)
print("GENERATING VISUALIZATION...")
print("=" * 60)

fig, ax = plt.subplots(figsize=(6, 6))

# Plot eigenvectors scaled by their eigenvalues
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    
    # Original Eigenvector (Normalized)
    ax.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', alpha=0.6, label='Original v' if i==0 else "")
    
    # Transformed Eigenvector (Av or λv)
    ax.quiver(0, 0, lam*v[0], lam*v[1], angles='xy', scale_units='xy', scale=1, 
              color='red', alpha=0.6, label='Transformed λv (Av)' if i==0 else "")

# Set plot adjustments
ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.axhline(0, color='gray', lw=0.5, ls='--')
ax.axvline(0, color='gray', lw=0.5, ls='--')
ax.grid(True, linestyle=':', alpha=0.6)
ax.set_aspect('equal')
ax.set_title("Eigenvectors: Preservation of Direction")
ax.legend()

print("Plotting complete. Call plt.show() if running inside a notebook or script.")
# plt.show()


# ============================================================
# PHASE 4 SUMMARY
# ============================================================
#
# Remember:
#
# Eigenvector (v)
# = The vector that doesn't rotate when multiplied by matrix A.
#
# Eigenvalue (λ)
# = The factor by which that eigenvector stretches or shrinks.
#
# Determinant Connection
# = Found by forcing det(A - λI) = 0.
#
# Diagonalization
# = Packaging transformations into an easily-scaly format (A = VΛV^-1).
#
# ============================================================

print("\n" + "=" * 60)
print("PHASE 4 COMPLETE")
print("=" * 60)

print("Direction Preservation Concept ✔")
print("Eigenpair Calculation (np.linalg.eig) ✔")
print("Av = λv Proof Verification ✔")
print("Matrix Diagonalization Reconstruction ✔")
print("Eigen Vector Axis Visualization Map ✔")
print("AI Connections Checked ✔")