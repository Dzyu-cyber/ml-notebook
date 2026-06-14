# ============================================================
# PHASE 5: SVD & PCA
# ============================================================
#
# GOAL:
# Finish AI-relevant linear algebra via data compression and reduction.
#
# Core Ideas:
#
# 1. Singular Value Decomposition (A = U * Sigma * V^T)
# 2. Low-Rank Matrix Approximation (Compression)
# 3. Principal Component Analysis (Max Variance Projection)
#
# AI Relevance:
#
# - Dimensionality Reduction & Visualization
# - Recommender Systems (Matrix Factorization)
# - Feature Reduction & Noise Filtering
#
# ============================================================

import numpy as np
from sklearn.decomposition import PCA

# ============================================================
# 1. SVD IMPLEMENTATION (NUMPY)
# ============================================================
print("=" * 60)
print("SVD USING NUMPY")
print("=" * 60)

# Define a non-square matrix (e.g., 4 samples, 2 features)
A = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8]
], dtype=float)

print("Original Matrix A (4x2):\n", A)

# Perform standard SVD
U, s, Vt = np.linalg.svd(A, full_matrices=False)

# Reconstruct Sigma into a full diagonal matrix matching dimensions
Sigma = np.diag(s)

print("\nMatrix U (Left Singular Vectors):\n", U)
print("\nSingular Values (s, sorted by power):\n", s)
print("\nMatrix V^T (Right Singular Vectors):\n", Vt)

# Verify reconstruction: A = U * Sigma * V^T
A_reconstructed = U @ Sigma @ Vt
print("\nReconstructed Matrix Perfect?", np.allclose(A, A_reconstructed))


# ============================================================
# 2. MATRIX COMPRESSION VIA LOW-RANK APPROXIMATION
# ============================================================
print("\n" + "=" * 60)
print("SVD COMPRESSION (RANK-1 APPROXIMATION)")
print("=" * 60)

# Keep only the largest singular value, set the rest to 0
Sigma_compressed = np.copy(Sigma)
Sigma_compressed[1, 1] = 0.0  # Drop the second component

A_compressed = U @ Sigma_compressed @ Vt
print("Rank-1 Compressed Approximation of A:\n", A_compressed)
print("\nNotice how it captures the core trend of the original matrix!")


# ============================================================
# 3. PCA IMPLEMENTATION (SKLEARN)
# ============================================================
print("\n" + "=" * 60)
print("PCA USING SKLEARN")
print("=" * 60)

# Mock dataset: 5 data points with highly correlated features (redundant info)
# Feature 2 is roughly double Feature 1 + some noise
X = np.array([
    [1.0, 2.1],
    [2.0, 3.9],
    [3.0, 6.2],
    [4.0, 8.1],
    [5.0, 9.8]
])

print("Original Dataset X (5 samples, 2 features):\n", X)

# Initialize PCA to reduce 2 features down to 1 Principal Component
pca = PCA(n_components=1)

# Fit PCA and transform the data
X_reduced = pca.fit_transform(X)

print("\nPrincipal Components (Direction axes of max variance):\n", pca.components_)
print("\nExplained Variance Ratio (How much info is kept):")
print(f"{pca.explained_variance_ratio_[0] * 100:.2f}% of the information was kept in 1D!")

print("\nReduced Data (Projected onto 1D Space):\n", X_reduced)


# ============================================================
# PHASE 5 SUMMARY & STOP CONDITION CHECK
# ============================================================
print("\n" + "=" * 60)
print("PHASE 5 COMPLETE")
print("=" * 60)

print("SVD Matrix Factorization (U, Sigma, Vt) ✔")
print("Information Extraction & Compression ✔")
print("PCA Dimensionality Reduction ✔")
print("Explained Variance Extraction ✔")