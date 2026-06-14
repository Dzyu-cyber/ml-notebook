# =============================================================================
# PROJECT 1 — LINEAR ALGEBRA PLAYGROUND
# =============================================================================
# PURPOSE:
#   This project is not just "let's play with matrices."
#   Every operation here maps directly to something in ML/DL.
#   Work through every section. Understand WHY each operation exists.
#
# WHAT YOU'LL IMPLEMENT:
#   1. Vector space operations
#   2. Matrix transformations (visualized via data)
#   3. Solving linear systems
#   4. PCA from scratch (covariance → eigenvectors → projection)
#   5. Least squares regression via Normal Equations
#   6. Image compression via SVD (low-rank approximation)
# =============================================================================

import numpy as np

np.random.seed(42)

def section(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

def subsection(title):
    print(f"\n  --- {title} ---")


# =============================================================================
# PART 1: VECTOR SPACE OPERATIONS
# =============================================================================
# THEORY:
# A vector space is a set of vectors with two operations: addition and scalar
# multiplication. Every point in your dataset IS a vector in some space.
# Understanding vector operations = understanding how data relates to itself.

section("PART 1: Vector Space Operations")

# --- Linear Combination ---
# THEORY: A linear combination of vectors v1, v2, ..., vk with scalars a1..ak is:
#   a1*v1 + a2*v2 + ... + ak*vk
# NEURAL NETWORK CONNECTION: Every neuron output is a linear combination of inputs.
#   output = w1*x1 + w2*x2 + ... + wn*xn + b
subsection("Linear Combination")
v1 = np.array([1.0, 0.0, 0.0])   # unit x
v2 = np.array([0.0, 1.0, 0.0])   # unit y
v3 = np.array([0.0, 0.0, 1.0])   # unit z

point = 3 * v1 + (-2) * v2 + 5 * v3
print(f"  3*v1 + (-2)*v2 + 5*v3 = {point}")
print(f"  This is just the point (3, -2, 5) — every point is a linear combo of basis vectors")

# --- Span and Linear Independence ---
# THEORY: The SPAN of a set of vectors is all linear combinations you can form.
# Vectors are LINEARLY INDEPENDENT if none can be expressed as a combo of others.
# A matrix's RANK = number of linearly independent rows/columns.
# LOW RANK → redundant features → can compress without losing info (SVD/PCA).
subsection("Rank and Linear Independence")
A_full_rank = np.array([[1, 0, 0],
                         [0, 1, 0],
                         [0, 0, 1]])   # identity — 3 independent rows
A_low_rank  = np.array([[1, 2, 3],
                         [2, 4, 6],    # row 2 = 2 * row 1 (dependent!)
                         [0, 1, 0]])

print(f"  Rank of full-rank matrix : {np.linalg.matrix_rank(A_full_rank)} (expected 3)")
print(f"  Rank of low-rank matrix  : {np.linalg.matrix_rank(A_low_rank)}  (expected 2)")
print(f"  → Low rank means one row is redundant — data lives in a lower-dim subspace")

# --- Projections ---
# THEORY: The projection of vector b onto vector a gives the component of b
# that lies ALONG a. Formula: proj_a(b) = (b·a / a·a) * a
# Applications: least squares, attention mechanisms, PCA
subsection("Vector Projection")
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])
proj = (np.dot(b, a) / np.dot(a, a)) * a
print(f"  a = {a}, b = {b}")
print(f"  proj_a(b) = {proj}")
residual = b - proj    # component of b PERPENDICULAR to a
print(f"  residual  = {residual}")
print(f"  proj · residual = {np.dot(proj, residual):.10f}  (should be 0 — perpendicular)")

# --- Gram-Schmidt Orthogonalization ---
# THEORY: Given linearly independent vectors, Gram-Schmidt produces an
# ORTHONORMAL basis (all vectors perpendicular to each other, unit length).
# This is the foundation of QR decomposition.
# ML use: stabilizing neural network training, Householder reflections.
subsection("Gram-Schmidt Orthogonalization")
def gram_schmidt(vectors):
    """Orthonormalize a list of vectors using Gram-Schmidt."""
    basis = []
    for v in vectors:
        v = v.copy().astype(float)
        # Subtract projections onto all already-found basis vectors
        for u in basis:
            v -= np.dot(v, u) * u    # v = v - proj_u(v)
        norm = np.linalg.norm(v)
        if norm > 1e-10:             # skip if numerically zero (dependent vector)
            basis.append(v / norm)   # normalize to unit length
    return np.array(basis)

vecs = [np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0])]
Q = gram_schmidt(vecs)
print(f"  Orthonormal basis Q:\n{Q.round(4)}")
# Verify: Q @ Q.T should be Identity (orthonormal)
print(f"  Q @ Q.T (should be I):\n{np.round(Q @ Q.T, 8)}")


# =============================================================================
# PART 2: MATRIX AS A LINEAR TRANSFORMATION
# =============================================================================
# THEORY:
# Every matrix A represents a LINEAR TRANSFORMATION of space.
# When you multiply A @ x, you're transforming the vector x.
# Key transformations: rotation, scaling, shearing, projection.
#
# In ML:
#   Each weight matrix in a neural network transforms the data representation.
#   Stacking layers = composing transformations.
#   The network learns the "best" transformation for the task.

section("PART 2: Matrix as Linear Transformation")

# Create a set of 2D points (unit circle)
theta = np.linspace(0, 2 * np.pi, 16)
circle_points = np.vstack([np.cos(theta), np.sin(theta)])  # (2, 16)

# --- Scaling matrix ---
# THEORY: Diagonal matrix with scale factors on diagonal
# [[sx, 0], [0, sy]] scales x-axis by sx, y-axis by sy
S = np.array([[2.0, 0.0],
              [0.0, 0.5]])   # stretch x by 2, compress y by 2
scaled = S @ circle_points
print(f"\n  Scaling matrix S:\n{S}")
print(f"  Point (1,0) → {S @ np.array([1.0, 0.0])}")  # (2, 0)
print(f"  Point (0,1) → {S @ np.array([0.0, 1.0])}")  # (0, 0.5)

# --- Rotation matrix ---
# THEORY: [[cos θ, -sin θ], [sin θ, cos θ]] rotates by angle θ.
# det(R) = 1, R^T = R^{-1} — preserves distances (isometry).
def rotation_matrix(theta_deg):
    theta_rad = np.radians(theta_deg)
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s], [s, c]])

R45 = rotation_matrix(45)
print(f"\n  Rotation 45°:\n{R45.round(4)}")
print(f"  Point (1,0) → {(R45 @ np.array([1.0, 0.0])).round(4)}")  # (√2/2, √2/2)
print(f"  det(R45) = {np.linalg.det(R45):.6f}  (should be 1)")

# --- Shear matrix ---
# THEORY: [[1, k], [0, 1]] shifts x by k times y, keeps y fixed.
# Shear changes shape but NOT area.
shear = np.array([[1.0, 0.5],
                  [0.0, 1.0]])
sheared = shear @ circle_points
print(f"\n  Shear matrix:\n{shear}")
print(f"  det(shear) = {np.linalg.det(shear):.4f}  (area preserved = det 1)")

# --- Visualize transformations with data ---
subsection("Eigenvalue Interpretation of Transformations")
# THEORY: The eigenvectors of a transformation matrix give the DIRECTIONS
# that are only SCALED (not rotated) by the transformation.
# Eigenvalues give the SCALE FACTORS in those directions.
A_transform = np.array([[3.0, 1.0],
                         [0.0, 2.0]])
vals, vecs_eigen = np.linalg.eig(A_transform)
print(f"\n  Transformation matrix A:\n{A_transform}")
print(f"  Eigenvalues  : {vals}")
print(f"  Eigenvectors (columns):\n{vecs_eigen.round(4)}")
print(f"  → λ1={vals[0]:.1f}: stretches along eigenvector {vecs_eigen[:,0].round(3)}")
print(f"  → λ2={vals[1]:.1f}: stretches along eigenvector {vecs_eigen[:,1].round(3)}")


# =============================================================================
# PART 3: SOLVING LINEAR SYSTEMS
# =============================================================================
# THEORY:
# Ax = b represents a system of m equations in n unknowns.
# Cases:
#   m = n: square system → unique solution if A is invertible
#   m > n: overdetermined → no exact solution → least squares
#   m < n: underdetermined → infinitely many solutions
#
# ML Connection: Least squares IS the closed-form solution to linear regression!

section("PART 3: Solving Linear Systems")

# --- Exact square system ---
subsection("Square System (Exact Solution)")
# Example: find [x, y, z] such that:
#   2x +  y + z = 4
#    x + 3y + z = 7
#    x +  y + 2z = 6
A_sys = np.array([[2.0, 1.0, 1.0],
                   [1.0, 3.0, 1.0],
                   [1.0, 1.0, 2.0]])
b_sys = np.array([4.0, 7.0, 6.0])

# Method 1: numpy solve (uses LU decomposition internally — stable and fast)
x_sol = np.linalg.solve(A_sys, b_sys)
print(f"\n  Solution x = {x_sol.round(4)}")
print(f"  Verify A @ x = {(A_sys @ x_sol).round(6)}")  # should match b_sys
residual_exact = b_sys - A_sys @ x_sol
print(f"  Residual ||b - Ax|| = {np.linalg.norm(residual_exact):.2e}")  # ~0

# Method 2: via inverse (less stable, show for understanding)
x_inv = np.linalg.inv(A_sys) @ b_sys
print(f"  Via inverse  : {x_inv.round(4)} (same answer, worse numerics)")

# --- Overdetermined: Least Squares ---
subsection("Overdetermined System (Least Squares)")
# THEORY: When we have MORE equations than unknowns (m > n), no exact solution.
# Least squares finds x that MINIMIZES ||Ax - b||²
# Normal equations: A^T A x = A^T b → x = (A^T A)^{-1} A^T b
# This IS linear regression! Each equation = one data point.
A_over = np.array([[1.0, 1.0],
                    [1.0, 2.0],
                    [1.0, 3.0],
                    [1.0, 4.0],
                    [1.0, 5.0]])  # design matrix: column of 1s (bias) + feature
b_over = np.array([2.1, 3.9, 6.2, 7.8, 10.1])  # noisy observations of y = 2x + 0

# Normal equations solution
x_ls, residuals, rank, sv = np.linalg.lstsq(A_over, b_over, rcond=None)
print(f"\n  Least squares solution [bias, slope] = {x_ls.round(4)}")
print(f"  True underlying line: y ≈ {x_ls[1]:.2f}x + {x_ls[0]:.2f}")
print(f"  Sum of squared residuals: {residuals[0]:.4f}" if len(residuals) else "  (no residuals returned for non-square)")

# Manual: normal equations
ATA = A_over.T @ A_over
ATb = A_over.T @ b_over
x_normal = np.linalg.solve(ATA, ATb)
print(f"  Via normal equations: {x_normal.round(4)} (same answer)")

# Visualize fit quality
y_pred = A_over @ x_ls
r_squared = 1 - np.sum((b_over - y_pred)**2) / np.sum((b_over - b_over.mean())**2)
print(f"  R² = {r_squared:.4f} (1.0 = perfect fit)")


# =============================================================================
# PART 4: PCA FROM SCRATCH
# =============================================================================
# THEORY:
# Principal Component Analysis (PCA) finds the directions (principal components)
# in which the data varies the MOST. These are the eigenvectors of the
# covariance matrix, ordered by eigenvalue (largest = most variance).
#
# ALGORITHM:
#   1. Center the data (subtract mean)
#   2. Compute covariance matrix: C = (1/N) X^T X  (after centering)
#   3. Eigendecompose C: C = V Λ V^T
#   4. Sort eigenvectors by eigenvalue (descending)
#   5. Project data onto top-k eigenvectors
#
# ML Applications:
#   - Dimensionality reduction before training
#   - Visualization of high-dimensional data (reduce to 2D)
#   - Removing correlated features
#   - Data compression

section("PART 4: PCA from Scratch")

# Generate correlated 2D data (simulate real-world correlation)
np.random.seed(99)
n = 200
# Two correlated features: y ≈ 2x + noise
x_raw = np.random.randn(n)
y_raw = 2 * x_raw + 0.5 * np.random.randn(n)
X_pca = np.column_stack([x_raw, y_raw])   # (200, 2)
print(f"\n  Dataset shape: {X_pca.shape}")
print(f"  Correlation between features: {np.corrcoef(X_pca.T)[0,1]:.4f}")

# Step 1: Center the data
X_centered = X_pca - X_pca.mean(axis=0)
print(f"  Mean before centering: {X_pca.mean(axis=0).round(4)}")
print(f"  Mean after centering : {X_centered.mean(axis=0).round(10)}")

# Step 2: Covariance matrix
# THEORY: C_ij = E[(X_i - μ_i)(X_j - μ_j)] = covariance of feature i with j
# Diagonal: variance of each feature.
# Off-diagonal: how much features co-vary.
# For PCA we want the matrix to be symmetric (and it always is by definition).
C = (X_centered.T @ X_centered) / (n - 1)   # unbiased estimate
print(f"\n  Covariance matrix C:\n{C.round(4)}")
print(f"  Var(x1) = {C[0,0]:.4f}, Var(x2) = {C[1,1]:.4f}, Cov(x1,x2) = {C[0,1]:.4f}")

# Step 3: Eigendecomposition of covariance matrix
# Use eigh (for symmetric matrices — more numerically stable)
eigenvalues, eigenvectors = np.linalg.eigh(C)   # eigenvalues in ASCENDING order

# Step 4: Sort in DESCENDING order
sort_idx = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[sort_idx]
eigenvectors = eigenvectors[:, sort_idx]

print(f"\n  Eigenvalues (variance explained by each PC): {eigenvalues.round(4)}")
print(f"  Principal components (columns):\n{eigenvectors.round(4)}")

# Explained variance ratio
var_ratio = eigenvalues / eigenvalues.sum()
cum_var    = np.cumsum(var_ratio)
print(f"\n  Explained variance ratio: {var_ratio.round(4)}")
print(f"  Cumulative variance      : {cum_var.round(4)}")
print(f"  PC1 explains {var_ratio[0]*100:.1f}% of variance")
print(f"  PC2 explains {var_ratio[1]*100:.1f}% of variance")

# Step 5: Project data onto top-1 PC (dimensionality reduction 2D → 1D)
PC1 = eigenvectors[:, 0]   # first principal component
X_projected_1d = X_centered @ PC1    # (200,) — data projected to PC1 axis
X_projected_2d = X_centered @ eigenvectors   # (200, 2) — full PCA transform

print(f"\n  Original shape : {X_centered.shape}")
print(f"  After PCA (1D) : {X_projected_1d.shape}")
print(f"  After PCA (2D) : {X_projected_2d.shape}")

# Reconstruction from 1 PC — and measure reconstruction error
X_reconstructed = X_projected_1d[:, np.newaxis] * PC1[np.newaxis, :]
recon_error = np.mean(np.sum((X_centered - X_reconstructed)**2, axis=1))
print(f"\n  Mean squared reconstruction error (1 PC): {recon_error:.4f}")
print(f"  This is the variance 'lost' = eigenvalue of PC2: {eigenvalues[1]:.4f}")

# Key insight
print(f"\n  KEY INSIGHT:")
print(f"  The first principal component direction is: {PC1.round(4)}")
print(f"  This is roughly [1, 2] / ||[1,2]|| = the direction y ≈ 2x")
print(f"  PCA automatically found the main direction of variation in our data!")


# =============================================================================
# PART 5: LEAST SQUARES REGRESSION (NORMAL EQUATIONS)
# =============================================================================
# THEORY:
# Linear Regression: predict y = Xθ where θ = [θ₀, θ₁, ..., θₙ] (weights)
# Loss: L(θ) = ||y - Xθ||² = (y - Xθ)^T (y - Xθ)
# Setting dL/dθ = 0 gives the Normal Equations: X^T X θ = X^T y
# Solution: θ* = (X^T X)^{-1} X^T y = X^+ y (pseudo-inverse)
#
# This is the CLOSED-FORM solution to linear regression.
# For large datasets, gradient descent is used instead — but understanding
# the normal equations gives intuition for what optimization is doing.

section("PART 5: Least Squares Regression via Normal Equations")

# Generate dataset: y = 3x₁ - 2x₂ + 1.5 + noise
np.random.seed(7)
N_reg, D = 100, 2
X_reg = np.random.randn(N_reg, D)
true_weights = np.array([1.5, 3.0, -2.0])   # [bias, w1, w2]
noise = 0.3 * np.random.randn(N_reg)
# Add bias column (column of 1s) as first column of design matrix
X_design = np.hstack([np.ones((N_reg, 1)), X_reg])   # (100, 3)
y_reg = X_design @ true_weights + noise

print(f"\n  Dataset: {N_reg} samples, {D} features")
print(f"  True weights [bias, w1, w2]: {true_weights}")

# --- Method 1: Normal Equations ---
# θ* = (X^T X)^{-1} X^T y
XTX = X_design.T @ X_design        # (3, 3)
XTy = X_design.T @ y_reg           # (3,)
theta_normal = np.linalg.solve(XTX, XTy)   # solve XTX @ θ = XTy
print(f"\n  Normal equations solution: {theta_normal.round(4)}")
print(f"  True weights            : {true_weights}")

# --- Method 2: Pseudo-inverse ---
X_pinv = np.linalg.pinv(X_design)    # (X^T X)^{-1} X^T computed via SVD
theta_pinv = X_pinv @ y_reg
print(f"  Pseudo-inverse solution : {theta_pinv.round(4)}")

# --- Method 3: lstsq (recommended in practice) ---
theta_lstsq, _, _, _ = np.linalg.lstsq(X_design, y_reg, rcond=None)
print(f"  lstsq solution          : {theta_lstsq.round(4)}")

# Evaluate predictions
y_pred_reg = X_design @ theta_normal
mse = np.mean((y_reg - y_pred_reg)**2)
ss_tot = np.sum((y_reg - y_reg.mean())**2)
ss_res = np.sum((y_reg - y_pred_reg)**2)
r2 = 1 - ss_res / ss_tot

print(f"\n  MSE  = {mse:.4f}")
print(f"  RMSE = {np.sqrt(mse):.4f} (noise σ was 0.3, so this makes sense)")
print(f"  R²   = {r2:.4f}")

# Geometric interpretation of least squares:
# The prediction y_hat = X @ theta is the PROJECTION of y onto the column space of X.
# The residual (y - y_hat) is PERPENDICULAR to the column space.
residual_vec = y_reg - y_pred_reg
# Verify residuals are orthogonal to each column of X
print(f"\n  Orthogonality check (X^T @ residual should be ≈ 0):")
print(f"  {(X_design.T @ residual_vec).round(8)}")


# =============================================================================
# PART 6: IMAGE COMPRESSION VIA SVD
# =============================================================================
# THEORY:
# SVD decomposes A (m×n) = U Σ V^T
# Keeping only the top-k singular values/vectors gives the BEST rank-k
# approximation of A in the Frobenius norm (Eckart-Young theorem).
#
# Image compression:
#   - Original: m × n = m*n values
#   - Rank-k approx: store U (m×k) + Σ (k) + V^T (k×n) = k(m+n+1) values
#   - Compression ratio = k(m+n+1) / (m*n)
#
# This shows exactly how much "information" each singular value carries.

section("PART 6: Image Compression via SVD (Synthetic)")

# Simulate a grayscale image (in practice you'd use a real image)
# Let's create a structured image: gradient + some patterns
np.random.seed(0)
m, n = 50, 80
# Low-rank signal + high-rank noise
rank3_signal = (np.random.randn(m, 1) @ np.random.randn(1, n) +
                np.random.randn(m, 1) @ np.random.randn(1, n) +
                np.random.randn(m, 1) @ np.random.randn(1, n))
noise_matrix = 0.3 * np.random.randn(m, n)
image = rank3_signal + noise_matrix

# Normalize to [0, 255]
image = (image - image.min()) / (image.max() - image.min()) * 255

print(f"\n  Synthetic image size: {m} × {n} = {m*n} values")
print(f"  True rank of signal  : {np.linalg.matrix_rank(rank3_signal)}")

# SVD decompose
U, S, VT = np.linalg.svd(image, full_matrices=False)   # thin SVD: U(50,50), S(50), VT(50,80)
print(f"\n  U shape: {U.shape}, S shape: {S.shape}, VT shape: {VT.shape}")
print(f"  Top 10 singular values: {S[:10].round(2)}")

# Variance explained (singular values² ∝ variance)
sv_sq = S ** 2
explained = sv_sq / sv_sq.sum()
print(f"\n  Fraction of 'energy' in top k singular values:")
for k in [1, 2, 3, 5, 10, 20]:
    cum = explained[:k].sum() * 100
    storage = k * (m + n + 1)
    compression = storage / (m * n) * 100
    print(f"    k={k:2d}: {cum:5.1f}% energy, storage {storage:5d} values ({compression:.1f}% of original)")

# Reconstruct at various ranks and compute error
print(f"\n  Reconstruction errors (Frobenius norm / original Frobenius):")
original_fnorm = np.linalg.norm(image, 'fro')
for k in [1, 2, 3, 5, 10]:
    # Rank-k approximation
    image_approx = U[:, :k] * S[:k] @ VT[:k, :]
    error = np.linalg.norm(image - image_approx, 'fro') / original_fnorm
    print(f"    k={k:2d}: relative error = {error:.4f}, energy captured = {explained[:k].sum()*100:.1f}%")

# Verify Eckart-Young theorem: the rank-k SVD truncation IS the best rank-k approx
# (no other rank-k matrix can have smaller Frobenius norm error)
# The remaining error equals sqrt(sum of squared remaining singular values)
k_test = 3
remaining_sv_error = np.sqrt(np.sum(S[k_test:]**2))
actual_error = np.linalg.norm(image - U[:, :k_test] * S[:k_test] @ VT[:k_test, :], 'fro')
print(f"\n  Eckart-Young verification (k=3):")
print(f"    sqrt(Σ σ_i² for i>k) = {remaining_sv_error:.4f}")
print(f"    actual reconstruction error = {actual_error:.4f}")
print(f"    Match: {np.isclose(remaining_sv_error, actual_error)}")


# =============================================================================
# SUMMARY
# =============================================================================

section("PROJECT 1 COMPLETE — Summary")
print("""
  What you built and what it means:

  ✅ Vector operations   → foundation of dot products, attention, activations
  ✅ Gram-Schmidt        → QR decomposition, orthonormal bases
  ✅ Transformations     → every weight matrix transforms space
  ✅ Linear systems      → Ax=b underlies all of linear regression
  ✅ PCA from scratch    → covariance → eig → project: dimensionality reduction
  ✅ Normal equations    → closed-form linear regression solution
  ✅ SVD compression     → low-rank approx, Eckart-Young theorem

  Key connections to ML:
    Neuron output      = linear combination of inputs
    Dense layer        = matrix multiplication (data transformation)
    Linear regression  = least squares = projection onto column space
    PCA                = eigendecomposition of covariance matrix
    SVD                = generalization of eigendecomp for any matrix
    Attention          = Q @ K.T / sqrt(d) = weighted dot products
""")
