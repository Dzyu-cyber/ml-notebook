# ============================================================
# PHASE 3: EXPECTATION & VARIANCE
# ============================================================
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

print("=" * 60)
print("1. GENERATING FEATURE DATASET")
print("=" * 60)

# Simulate two features for 5,000 items (e.g., House Size vs House Price)
# Feature X: House Size in square feet
X = np.random.normal(loc=2000, scale=500, size=5000)
# Feature Y: House Price (Strongly dependent on X + some added noise)
Y = (X * 150) + np.random.normal(loc=50000, scale=20000, size=5000)

print(f"Feature X (First 3 entries): {X[:3]}")
print(f"Feature Y (First 3 entries): {Y[:3]}")


print("\n" + "=" * 60)
print("2. COMPUTING BASIC EXPECTATION & SPREAD")
print("=" * 60)

# Expected Value (Mean)
mean_X = np.mean(X)
mean_Y = np.mean(Y)

# Variance
var_X = np.var(X)
var_Y = np.var(Y)

# Standard Deviation
std_X = np.std(X)
std_Y = np.std(Y)

print(f"Expected Value E[X] : {mean_X:.2f}")
print(f"Expected Value E[Y] : {mean_Y:.2f}")
print(f"Variance Var(X)     : {var_X:.2f}")
print(f"Variance Var(Y)     : {var_Y:.2f}")
print(f"Std Deviation σ_X   : {std_X:.2f} (Square root of variance: {np.sqrt(var_X):.2f})")


print("\n" + "=" * 60)
print("3. COMPUTING JOINT RELATIONSHIPS (COVARIANCE & CORRELATION)")
print("=" * 60)

# Covariance Matrix calculation
# NumPy returns a matrix: [[Var(X), Cov(X,Y)], [Cov(Y,X), Var(Y)]]
cov_matrix = np.cov(X, Y)
covariance_XY = cov_matrix[0, 1]

# Correlation Coefficient Matrix calculation
# NumPy returns a matrix: [[Corr(X,X), Corr(X,Y)], [Corr(Y,X), Corr(Y,Y)]]
corr_matrix = np.corrcoef(X, Y)
correlation_XY = corr_matrix[0, 1]

print("Full Covariance Matrix:\n", cov_matrix)
print(f"\nExtracted Covariance(X, Y): {covariance_XY:.2f}")
print(f"Extracted Correlation(X, Y) : {correlation_XY:.4f}")

print("\nAI Insight: The correlation is extremely close to 1.0.")
print("This means Feature Y shares a massive linear relationship with Feature X.")
print("=" * 60)