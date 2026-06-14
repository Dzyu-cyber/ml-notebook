# ============================================================
# PHASE 3: ORTHOGONALITY & PROJECTIONS
# ============================================================
#
# GOAL:
# Understand geometry used in ML embeddings, least squares, and PCA.
#
# Core Ideas:
#
# 1. Dot Product as Projection
# 2. Orthogonal Vectors
# 3. Orthogonal Subspaces
# 4. Vector Projections (Shadows)
# 5. Error Vector (e = b - p)
# 6. Projection Matrix (P)
# 7. Cosine Similarity & Distance
# 8. Change of Basis
#
# AI Relevance:
#
# - Word & Sentence Embeddings
# - Semantic Similarity Search
# - Principal Component Analysis (PCA)
# - Linear Regression (Least Squares)
# - Attention Mechanisms (Transformers)
# - Feature De-correlation
#
# ============================================================

import numpy as np

# ============================================================
# DOT PRODUCT AS PROJECTION
# ============================================================
#
# Geometric view (3Blue1Brown):
#
# The dot product is the length of the shadow of vector 'b' 
# cast onto vector 'a', multiplied by the length of 'a'.
#
# Formula:
#
# a . b = ||a|| * ||b|| * cos(theta)
#
# If vectors are normalized (length = 1), the dot product 
# IS exactly the length of the projection shadow.
#
# ============================================================

print("=" * 60)
print("DOT PRODUCT & GEOMETRIC GEOMETRY")
print("=" * 60)

a = np.array([3, 4, 0])
b = np.array([1, 2, 5])

dot_product = np.dot(a, b)

print("Vector a:", a)
print("Vector b:", b)
print("Dot Product (a . b) =", dot_product)


# ============================================================
# ORTHOGONALITY
# ============================================================
#
# Orthogonal = Perpendicular (90-degree angle).
#
# Test condition:
#
# a . b = 0
#
# Because cos(90°) = 0, driving the product to zero.
#
# Pythagorean Theorem in Vector Form:
#
# ||a + b||^2 = ||a||^2 + ||b||^2
#
# ============================================================

print("\n" + "=" * 60)
print("ORTHOGONALITY")
print("=" * 60)

# Create an orthogonal vector to a in the xy-plane
c = np.array([-4, 3, 0])

dot_ac = np.dot(a, c)
print(f"a . c = {dot_ac}")

is_orthogonal = np.isclose(dot_ac, 0)
print(f"Are 'a' and 'c' orthogonal? {is_orthogonal}")

# Verify Pythagorean connection
norm_a_sq = np.linalg.norm(a)**2
norm_c_sq = np.linalg.norm(c)**2
norm_sum_sq = np.linalg.norm(a + c)**2

print(f"\n||a||^2 + ||c||^2 = {norm_a_sq + norm_c_sq}")
print(f"||a + c||^2       = {norm_sum_sq}")


# ============================================================
# VECTOR PROJECTIONS (1D SPACE)
# ============================================================
#
# Projecting vector 'b' onto the line spanned by vector 'a'.
#
# We want to break 'b' down into:
# b = p + e
#
# p = projection (shadow running along 'a')
# e = error vector (perpendicular to 'a')
#
# Formula:
#
# p = [ (a . b) / (a . a) ] * a
#
# ============================================================

print("\n" + "=" * 60)
print("VECTOR PROJECTIONS (1D)")
print("=" * 60)

# Calculate projection scalar component
scaling_factor = np.dot(a, b) / np.dot(a, a)
p = scaling_factor * a

# Calculate error vector
e = b - p

print("Projection vector p (shadow):", p)
print("Error vector e (perpendicular):", e)

# Verify that the error vector is strictly orthogonal to the line 'a'
print("Verification (a . e) =", np.dot(a, e)) # Should be practically 0


# ============================================================
# PROJECTION MATRIX (HIGHER SPACES)
# ============================================================
#
# Gilbert Strang's Core Formula:
#
# To project a vector 'b' onto a multi-dimensional column 
# space of matrix A, we use a projection matrix P.
#
# P = A * (A^T * A)^-1 * A^T
#
# Output Projection Vector:
#
# p = P * b
#
# Properties of P:
# 1. P^2 = P  (Projecting a shadow twice changes nothing)
# 2. P^T = P  (Symmetric matrix)
#
# ============================================================

print("\n" + "=" * 60)
print("PROJECTION MATRIX (SUBSPACE)")
print("=" * 60)

# Matrix A defines a 2D subspace (plane) in 3D space
A_mat = np.array([
    [1, 0],
    [1, 1],
    [0, 1]
])

b_vec = np.array([2, 3, 4])

# Calculate Projection Matrix: P = A(A^T A)^-1 A^T
AtA_inv = np.linalg.inv(A_mat.T @ A_mat)
P = A_mat @ AtA_inv @ A_mat.T

# Project vector onto the plane
p_subspace = P @ b_vec

print("Projection Matrix P:\n", P)
print("\nProjection vector p onto subspace:", p_subspace)

# Verify identity property: P^2 == P
print("\nIs P^2 equal to P?", np.allclose(P @ P, P))


# ============================================================
# AI RELEVANCE: EMBEDDING DISTANCES
# ============================================================
#
# Cosine Similarity:
# Measures alignment of vectors, ignoring magnitude.
# Range: [-1, 1]
#
# Cosine Distance:
# 1 - Cosine Similarity
# Used in vector databases (Pinecone, Milvus, Chroma).
#
# ============================================================

print("\n" + "=" * 60)
print("AI: EMBEDDING SIMILARITY & DISTANCE")
print("=" * 60)

# Sample embeddings for words (e.g., King, Queen)
king_emb = np.array([0.25, 0.81, 0.04, 0.53])
queen_emb = np.array([0.27, 0.79, 0.05, 0.50])

# Math: (u . v) / (||u|| * ||v||)
cos_sim = np.dot(king_emb, queen_emb) / (np.linalg.norm(king_emb) * np.linalg.norm(queen_emb))
cos_dist = 1 - cos_sim

print(f"Cosine Similarity : {cos_sim:.6f}")
print(f"Cosine Distance   : {cos_dist:.6f}")


# ============================================================
# CHANGE OF BASIS
# ============================================================
#
# A vector is fixed in space, but its coordinates change 
# based on the grid systems (basis vectors) we use.
#
# If transformation matrix B contains new basis columns,
# and [x]_B is the coordinate in the new basis:
#
# x = B * [x]_B  =>  [x]_B = B^-1 * x
#
# ============================================================

print("\n" + "=" * 60)
print("CHANGE OF BASIS")
print("=" * 60)

# Standard vector coordinates
x_standard = np.array([5, 7])

# Custom non-standard basis matrix B
B = np.array([
    [2, 1],
    [1, 3]
])

# Find coordinates of x_standard in terms of basis B
x_in_B = np.linalg.solve(B, x_standard)

print("Coordinates in standard basis:", x_standard)
print("Coordinates in custom Basis B:", x_in_B)


# ============================================================
# AI CONNECTIONS
# ============================================================
#
# DOT PRODUCT
#
# Raw matching score (Attention query-key weights).
#
# ORTHOGONALITY
#
# Maximum independence. Zero leakage of features.
#
# PROJECTIONS
#
# Squashing high-dimensions down to closest fit.
#
# ERROR VECTOR (e)
#
# The information dropped or lost during projection.
#
# COSINE DISTANCE
#
# Standard engine of Vector Search/RAG systems.
#
# CHANGE OF BASIS
#
# Moving raw data into optimized hidden spaces.
#
# ============================================================

print("\n" + "=" * 60)
print("AI CONNECTIONS")
print("=" * 60)

print("""
Vector Databases  -> Cosine Distance calculations
Least Squares     -> Dropping perpendicular error vectors
PCA Projection    -> Maximizing variance along projected axes
Self-Attention    -> Query-Key dot products scaled by magnitude
Data Cleaning     -> De-correlating features via orthogonal bases
""")


# ============================================================
# PHASE 3 SUMMARY
# ============================================================
#
# Remember:
#
# Orthogonal 
# = Perpendicular (dot product is 0)
#
# Vector Projection
# = Dropping a flashlight shadow onto a line
#
# Matrix Projection
# = Finding the absolute closest vector in a subspace
#
# Error Vector (b - p)
# = Is ALWAYS perpendicular to the landing target space
#
# P^2 = P
# = Re-projecting an already projected shadow does nothing
#
# ============================================================

print("\n" + "=" * 60)
print("PHASE 3 COMPLETE")
print("=" * 60)

print("Dot Products as Shadows ✔")
print("Orthogonality Tests ✔")
print("Vector Projections ✔")
print("Projection Matrices (P) ✔")
print("Idempotency Property (P^2=P) ✔")
print("Cosine Distance Engines ✔")
print("Change of Basis ✔")
print("AI Connections ✔")