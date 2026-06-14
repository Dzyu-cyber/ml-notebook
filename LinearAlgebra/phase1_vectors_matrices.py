# ============================================================
# PHASE 1: VECTORS & MATRIX INTUITION
# ============================================================
#
# GOAL:
# Build geometric intuition for vectors and matrices.
#
# Core ideas:
# 1. Vectors are arrows in space.
# 2. Dot product measures alignment/similarity.
# 3. Matrices transform vectors.
# 4. Matrix multiplication combines transformations.
#
# AI Relevance:
# - Embeddings
# - Similarity Search
# - Attention
# - Neural Networks
# - Transformers
#
# ============================================================

import numpy as np

# ============================================================
# VECTOR CREATION
# ============================================================
#
# A vector is an ordered collection of numbers.
#
# Geometrically:
# Think of a vector as an arrow pointing somewhere.
#
# Example:
# [3,4]
#
# means:
# move 3 units in x-direction
# move 4 units in y-direction
#
# ============================================================

v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])

print("Vector 1:")
print(v1)

print("\nVector 2:")
print(v2)

# ============================================================
# VECTOR ADDITION
# ============================================================
#
# Formula:
#
# a + b
#
# Add components element-wise.
#
# Geometric intuition:
# Place the second vector at the tip of the first.
#
# Result:
# New vector formed by combining both movements.
#
# ============================================================

vector_addition = v1 + v2

print("\n==============================")
print("VECTOR ADDITION")
print("==============================")
print(vector_addition)

# ============================================================
# SCALAR MULTIPLICATION
# ============================================================
#
# Formula:
#
# c * v
#
# where c is a scalar.
#
# Geometric intuition:
#
# Positive scalar:
# Stretch vector
#
# Fraction:
# Shrink vector
#
# Negative:
# Reverse direction
#
# ============================================================

scalar_multiple = 3 * v1

print("\n==============================")
print("SCALAR MULTIPLICATION")
print("==============================")
print(scalar_multiple)

# ============================================================
# DOT PRODUCT
# ============================================================
#
# Formula:
#
# a · b
#
# Computational formula:
#
# a1*b1 + a2*b2 + ...
#
# Geometric formula:
#
# a·b = ||a|| ||b|| cos(theta)
#
# Meaning:
#
# Measures alignment between vectors.
#
# Large positive:
# Similar direction
#
# Zero:
# Orthogonal (perpendicular)
#
# Negative:
# Opposite direction
#
# ============================================================

dot_product = np.dot(v1, v2)

print("\n==============================")
print("DOT PRODUCT")
print("==============================")
print(dot_product)

# ============================================================
# VECTOR NORM (MAGNITUDE)
# ============================================================
#
# Formula:
#
# ||v||
#
# Example:
#
# [3,4]
#
# magnitude:
#
# sqrt(3^2 + 4^2)
#
# = 5
#
# Geometric intuition:
#
# Length of the vector.
#
# ============================================================

norm_v1 = np.linalg.norm(v1)

print("\n==============================")
print("VECTOR NORM")
print("==============================")
print(norm_v1)

# ============================================================
# COSINE SIMILARITY
# ============================================================
#
# Formula:
#
# cosine_similarity
# =
# (a·b)/(||a|| ||b||)
#
# Range:
#
# 1   -> identical direction
# 0   -> unrelated/perpendicular
# -1  -> opposite direction
#
# AI Relevance:
#
# Embeddings
# Similarity Search
# Recommendation Systems
# RAG
# Semantic Search
#
# ============================================================

cosine_similarity = (
    np.dot(v1, v2)
    /
    (np.linalg.norm(v1) * np.linalg.norm(v2))
)

print("\n==============================")
print("COSINE SIMILARITY")
print("==============================")
print(cosine_similarity)

# ============================================================
# MATRIX CREATION
# ============================================================
#
# Matrix:
#
# [1 2]
# [3 4]
#
# Important intuition:
#
# A matrix is NOT just a table of numbers.
#
# A matrix is a transformation.
#
# It takes vectors as input
# and produces new vectors as output.
#
# ============================================================

A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

print("\n==============================")
print("MATRIX A")
print("==============================")
print(A)

print("\n==============================")
print("MATRIX B")
print("==============================")
print(B)

# ============================================================
# MATRIX SHAPES
# ============================================================
#
# Shape:
#
# (rows, columns)
#
# Example:
#
# [1 2 3]
# [4 5 6]
#
# shape = (2,3)
#
# Important for AI:
#
# Input shape
# Batch shape
# Weight matrices
# Embedding matrices
#
# ============================================================

print("\n==============================")
print("MATRIX SHAPES")
print("==============================")
print("Shape of A:", A.shape)
print("Shape of B:", B.shape)

# ============================================================
# MATRIX-VECTOR MULTIPLICATION
# ============================================================
#
# Formula:
#
# Ax
#
# Matrix transforms vector x.
#
# Geometric intuition:
#
# Stretch
# Rotate
# Reflect
# Shear
#
# depending on matrix values.
#
# ============================================================

x = np.array([1, 2])

Ax = A @ x

print("\n==============================")
print("MATRIX-VECTOR MULTIPLICATION")
print("==============================")
print(Ax)

# ============================================================
# MATRIX MULTIPLICATION
# ============================================================
#
# Formula:
#
# AB
#
# Interpretation:
#
# First apply B
# Then apply A
#
# Matrix multiplication combines
# multiple transformations into one.
#
# ============================================================

AB = A @ B

print("\n==============================")
print("MATRIX MULTIPLICATION")
print("==============================")
print(AB)

# ============================================================
# IMPORTANT CONCEPT
# ============================================================
#
# AB != BA
#
# Matrix multiplication is generally
# NOT commutative.
#
# Order matters.
#
# Example:
#
# Rotate then Stretch
#
# usually differs from
#
# Stretch then Rotate
#
# ============================================================

BA = B @ A

print("\n==============================")
print("AB")
print("==============================")
print(AB)

print("\n==============================")
print("BA")
print("==============================")
print(BA)

print("\n==============================")
print("AB == BA ?")
print("==============================")
print(np.array_equal(AB, BA))

# ============================================================
# MATRIX TRANSPOSE
# ============================================================
#
# Formula:
#
# A^T
#
# Rows become columns.
#
# Example:
#
# [1 2 3]
# [4 5 6]
#
# becomes
#
# [1 4]
# [2 5]
# [3 6]
#
# AI Relevance:
#
# Attention:
# QK^T
#
# Linear Algebra:
# Orthogonality
# Projections
#
# ============================================================

AT = A.T

print("\n==============================")
print("TRANSPOSE")
print("==============================")
print(AT)

# ============================================================
# AI RELEVANCE SUMMARY
# ============================================================
#
# VECTORS:
#
# Used for:
# - Word embeddings
# - Sentence embeddings
# - Image embeddings
#
# DOT PRODUCT:
#
# Used for:
# - Similarity search
# - Semantic search
# - Attention
#
# MATRICES:
#
# Used for:
# - Neural network weights
# - Linear layers
# - Feature transformations
#
# TRANSPOSE:
#
# Used heavily in:
# - Attention mechanisms
# - Matrix algebra
#
# TRANSFORMERS:
#
# Q = XWq
# K = XWk
# V = XWv
#
# Attention scores:
#
# QK^T
#
# Neural Networks:
#
# y = Wx + b
#
# Nearly every modern AI model
# is built from vector and matrix
# operations.
#
# ============================================================

print("\n==============================")
print("PHASE 1 COMPLETE")
print("==============================")
print("Vectors ✔")
print("Vector Addition ✔")
print("Scalar Multiplication ✔")
print("Dot Product ✔")
print("Vector Norm ✔")
print("Matrix Creation ✔")
print("Matrix Shapes ✔")
print("Matrix Multiplication ✔")
print("Transpose ✔")
print("AI Connections ✔")