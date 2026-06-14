# ============================================================
# PHASE 2: SPACES, BASIS & SYSTEMS
# ============================================================
#
# GOAL:
# Understand how matrices represent information.
#
# Core Ideas:
#
# 1. Linear Combinations
# 2. Span
# 3. Basis
# 4. Dimension
# 5. Column Space
# 6. Null Space
# 7. Linear Independence
# 8. Rank
# 9. Determinant
# 10. Solving Ax = b
#
# AI Relevance:
#
# - Embedding Dimensions
# - Feature Spaces
# - Latent Spaces
# - Compression
# - Dimensionality Reduction
# - Feature Engineering
# - Redundant Features
#
# ============================================================

import numpy as np

# ============================================================
# CORE EQUATION
# ============================================================
#
# Ax = b
#
# A = transformation matrix
# x = input vector
# b = output vector
#
# Main Question:
#
# Given A and b,
# can we find x?
#
# ============================================================

print("=" * 60)
print("CORE EQUATION")
print("=" * 60)

A = np.array([
    [2, 1],
    [1, 3]
])

b = np.array([5, 6])

print("A =")
print(A)

print("\nb =")
print(b)

# ============================================================
# SOLVING Ax = b
# ============================================================
#
# NumPy:
#
# np.linalg.solve(A,b)
#
# Finds x such that:
#
# Ax = b
#
# ============================================================

print("\n" + "=" * 60)
print("SOLVING Ax = b")
print("=" * 60)

x = np.linalg.solve(A, b)

print("Solution x:")
print(x)

print("\nVerification:")
print(A @ x)

# ============================================================
# LINEAR COMBINATIONS
# ============================================================
#
# A linear combination is:
#
# c1*v1 + c2*v2 + ...
#
# where c1,c2,... are scalars.
#
# Linear combinations create new vectors.
#
# ============================================================

print("\n" + "=" * 60)
print("LINEAR COMBINATIONS")
print("=" * 60)

v1 = np.array([1, 0])
v2 = np.array([0, 1])

result = 3 * v1 + 2 * v2

print("v1 =", v1)
print("v2 =", v2)

print("\n3*v1 + 2*v2 =")
print(result)

# ============================================================
# SPAN
# ============================================================
#
# Span =
#
# All vectors reachable using
# linear combinations.
#
# Example:
#
# span{[1,0],[0,1]}
#
# = entire 2D plane
#
# ============================================================

print("\n" + "=" * 60)
print("SPAN")
print("=" * 60)

print("""
Span = all vectors that can be produced
using linear combinations.

span{[1,0],[0,1]}
creates the entire 2D plane.
""")

# ============================================================
# BASIS
# ============================================================
#
# A basis is:
#
# The smallest set of independent vectors
# that span a space.
#
# Requirements:
#
# 1. Span the space
# 2. Independent
#
# ============================================================

print("\n" + "=" * 60)
print("BASIS")
print("=" * 60)

basis = np.array([
    [1, 0],
    [0, 1]
])

print("Standard basis:")
print(basis)

# ============================================================
# DIMENSION
# ============================================================
#
# Dimension =
#
# Number of vectors in a basis.
#
# Examples:
#
# Line -> 1
# Plane -> 2
# Space -> 3
#
# ============================================================

print("\n" + "=" * 60)
print("DIMENSION")
print("=" * 60)

print("""
Line Dimension      = 1
Plane Dimension     = 2
3D Space Dimension  = 3
""")

# ============================================================
# AI RELEVANCE
# ============================================================
#
# Embedding dimensions:
#
# GPT embeddings may have hundreds
# or thousands of dimensions.
#
# Examples:
#
# 768 dimensions
# 1536 dimensions
# 4096 dimensions
#
# Every dimension represents
# a direction in feature space.
#
# ============================================================

print("\n" + "=" * 60)
print("AI: EMBEDDING DIMENSIONS")
print("=" * 60)

print("""
Word Embeddings
Sentence Embeddings
Image Embeddings

All live in high-dimensional spaces.
""")

# ============================================================
# COLUMN SPACE
# ============================================================
#
# Column Space =
#
# All possible outputs of A.
#
# If b is not in column space:
#
# Ax = b
#
# has no solution.
#
# ============================================================

print("\n" + "=" * 60)
print("COLUMN SPACE")
print("=" * 60)

print("""
Column Space:
All outputs a matrix can produce.

Represents information preserved
by the transformation.
""")

# ============================================================
# NULL SPACE
# ============================================================
#
# Null Space =
#
# All vectors x satisfying:
#
# Ax = 0
#
# Null space tells us:
#
# What information disappears.
#
# ============================================================

print("\n" + "=" * 60)
print("NULL SPACE")
print("=" * 60)

A_null = np.array([
    [1, 1],
    [2, 2]
])

print("Example Matrix:")
print(A_null)

print("""
Rows are multiples of each other.

Information is lost.

Null space exists.
""")

# ============================================================
# LINEAR INDEPENDENCE
# ============================================================
#
# Independent:
#
# No vector can be created
# from the others.
#
# Dependent:
#
# At least one vector is
# redundant.
#
# ============================================================

print("\n" + "=" * 60)
print("LINEAR INDEPENDENCE")
print("=" * 60)

independent_vectors = np.array([
    [1, 0],
    [0, 1]
])

dependent_vectors = np.array([
    [1, 1],
    [2, 2]
])

print("Independent Example:")
print(independent_vectors)

print("\nDependent Example:")
print(dependent_vectors)

# ============================================================
# CHECKING INDEPENDENCE
# ============================================================
#
# Rank == Number of vectors
#
# => Independent
#
# Otherwise:
#
# Dependent
#
# ============================================================

print("\n" + "=" * 60)
print("CHECKING INDEPENDENCE")
print("=" * 60)

rank_independent = np.linalg.matrix_rank(
    independent_vectors
)

rank_dependent = np.linalg.matrix_rank(
    dependent_vectors
)

print("Independent Rank:", rank_independent)
print("Dependent Rank:", rank_dependent)

if rank_independent == independent_vectors.shape[0]:
    print("Independent vectors are independent.")

if rank_dependent < dependent_vectors.shape[0]:
    print("Dependent vectors are dependent.")

# ============================================================
# RANK
# ============================================================
#
# Rank =
#
# Number of independent directions
# in a matrix.
#
# Higher Rank:
#
# More information.
#
# Lower Rank:
#
# More redundancy.
#
# ============================================================

print("\n" + "=" * 60)
print("RANK")
print("=" * 60)

rank_A = np.linalg.matrix_rank(A)

print("Rank of A:", rank_A)

# ============================================================
# AI RELEVANCE OF RANK
# ============================================================
#
# Rank helps detect:
#
# - Duplicate information
# - Redundant features
# - Correlated variables
#
# Example:
#
# Temperature(C)
# Temperature(F)
#
# One determines the other.
#
# ============================================================

print("\n" + "=" * 60)
print("AI: REDUNDANT FEATURES")
print("=" * 60)

print("""
High Rank:
More unique information

Low Rank:
More redundancy
""")

# ============================================================
# DETERMINANT
# ============================================================
#
# Determinant:
#
# det(A)
#
# Measures how much
# area/volume is scaled.
#
# det > 0
# Orientation preserved
#
# det < 0
# Orientation flipped
#
# det = 0
# Information lost
#
# ============================================================

print("\n" + "=" * 60)
print("DETERMINANT")
print("=" * 60)

det_A = np.linalg.det(A)

print("det(A) =", det_A)

# ============================================================
# SINGULAR MATRIX
# ============================================================
#
# det(A)=0
#
# Means:
#
# Matrix collapses dimensions.
#
# No inverse exists.
#
# ============================================================

print("\n" + "=" * 60)
print("SINGULAR MATRIX EXAMPLE")
print("=" * 60)

singular = np.array([
    [1, 2],
    [2, 4]
])

print(singular)

print("\ndet =", np.linalg.det(singular))

# ============================================================
# MATRIX INVERSE
# ============================================================
#
# A^-1
#
# Reverses transformation.
#
# Exists only when:
#
# det(A) != 0
#
# ============================================================

print("\n" + "=" * 60)
print("MATRIX INVERSE")
print("=" * 60)

A_inverse = np.linalg.inv(A)

print(A_inverse)

# ============================================================
# VERIFY INVERSE
# ============================================================
#
# A * A^-1 = I
#
# Identity Matrix
#
# ============================================================

print("\n" + "=" * 60)
print("VERIFY INVERSE")
print("=" * 60)

identity = A @ A_inverse

print(identity)

# ============================================================
# TRANSPOSE REVIEW
# ============================================================
#
# A^T
#
# Rows become columns.
#
# Important in:
#
# - Column Space
# - Null Space
# - Least Squares
# - PCA
#
# ============================================================

print("\n" + "=" * 60)
print("TRANSPOSE")
print("=" * 60)

print(A.T)

# ============================================================
# AI CONNECTIONS
# ============================================================
#
# SPAN
#
# Reachable representations.
#
# BASIS
#
# Minimal useful directions.
#
# DIMENSION
#
# Number of learned features.
#
# COLUMN SPACE
#
# Information preserved.
#
# NULL SPACE
#
# Information discarded.
#
# RANK
#
# Amount of unique information.
#
# DETERMINANT
#
# Whether information is lost.
#
# INVERSE
#
# Whether a transformation
# can be reversed.
#
# ============================================================

print("\n" + "=" * 60)
print("AI CONNECTIONS")
print("=" * 60)

print("""
Embeddings       -> High-dimensional spaces

Feature Spaces   -> Span and Basis

Compression      -> Null Space

PCA              -> Dimension Reduction

Feature Selection-> Rank

Redundant Features -> Linear Dependence

Latent Spaces    -> Learned Bases
""")

# ============================================================
# PHASE 2 SUMMARY
# ============================================================
#
# Remember:
#
# Span
# = all reachable vectors
#
# Basis
# = minimum independent vectors
#
# Dimension
# = size of basis
#
# Column Space
# = information preserved
#
# Null Space
# = information lost
#
# Rank
# = number of independent directions
#
# Determinant
# = scaling + invertibility
#
# ============================================================

print("\n" + "=" * 60)
print("PHASE 2 COMPLETE")
print("=" * 60)

print("Linear Combinations ✔")
print("Span ✔")
print("Basis ✔")
print("Dimension ✔")
print("Column Space ✔")
print("Null Space ✔")
print("Linear Independence ✔")
print("Rank ✔")
print("Determinant ✔")
print("Inverse ✔")
print("Solving Ax=b ✔")
print("AI Connections ✔")