# =============================================================================
# NUMPY COMPLETE MASTERFILE
# =============================================================================
# This file is your single source of truth for NumPy.
# Every section = theory notes in comments + runnable code.
# Read the comments. Run the code. Tweak and experiment.
#
# STRUCTURE:
#   SECTION 1  — What is NumPy & Why it Matters
#   SECTION 2  — Arrays: Creating, Shapes, Dimensions
#   SECTION 3  — Reshaping
#   SECTION 4  — Indexing: Slicing, Boolean, Fancy
#   SECTION 5  — Vectorized Operations
#   SECTION 6  — Aggregations & Statistical Functions
#   SECTION 7  — Linear Algebra
#   SECTION 8  — Broadcasting
#   SECTION 9  — Practical Patterns (things you'll use constantly in ML)
# =============================================================================

import numpy as np

# =============================================================================
# SECTION 1 — WHAT IS NUMPY & WHY IT MATTERS
# =============================================================================
#
# THEORY:
# Python lists are flexible but SLOW for numerical computation.
# A Python list [1, 2, 3] stores each element as a full Python object
# with type information, reference counts, etc. — huge overhead.
#
# NumPy arrays (ndarray) store data in a CONTIGUOUS BLOCK OF MEMORY
# with a FIXED TYPE. This means:
#   - CPU can operate on many elements in a single instruction (SIMD)
#   - No Python interpreter overhead per element
#   - Operations are implemented in C under the hood
#
# Benchmark intuition:
#   Python loop over 1 million elements: ~200ms
#   NumPy vectorized operation over same: ~1ms
#   That's a 200x speedup — this is why ML is possible at scale.
#
# The ndarray has:
#   - dtype  : the data type of each element (float32, int64, bool, etc.)
#   - shape  : tuple describing dimensions, e.g. (3, 4) = 3 rows, 4 cols
#   - ndim   : number of dimensions
#   - strides: how many bytes to step in each dimension (memory layout)
#
# In ML you will deal with:
#   - 1D arrays  → feature vectors, bias terms
#   - 2D arrays  → matrices, datasets (samples × features)
#   - 3D arrays  → image batches (batch × height × width)
#   - 4D arrays  → color image batches (batch × channels × height × width)
# =============================================================================

print("=" * 60)
print("SECTION 1 — NumPy Basics")
print("=" * 60)

# Checking the version
print(f"NumPy version: {np.__version__}")

# The fundamental object is numpy.ndarray
a = np.array([1, 2, 3])
print(f"\nObject type  : {type(a)}")
print(f"dtype        : {a.dtype}")   # NumPy inferred int64
print(f"shape        : {a.shape}")   # (3,) — a 1D array with 3 elements
print(f"ndim         : {a.ndim}")    # 1
print(f"size         : {a.size}")    # total number of elements = 3
print(f"itemsize     : {a.itemsize} bytes")  # bytes per element


# =============================================================================
# SECTION 2 — CREATING ARRAYS
# =============================================================================
#
# THEORY:
# There are many ways to create arrays. The key insight is that you almost
# NEVER manually type out large arrays — you construct them programmatically.
#
# Common patterns in ML code:
#   np.zeros     → initialize weight matrices to zero
#   np.ones      → bias vectors, ones matrices
#   np.random.*  → weight initialization (critical for neural nets)
#   np.arange    → iterating over ranges, creating index arrays
#   np.linspace  → plotting, learning rate schedules
#   np.eye       → identity matrices in linear algebra
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 2 — Creating Arrays")
print("=" * 60)

# --- From Python lists ---
# 1D
v = np.array([10, 20, 30, 40])
print(f"\nFrom list 1D : {v}")

# 2D — note: list of lists = matrix
M = np.array([[1, 2, 3],
              [4, 5, 6]])
print(f"From list 2D :\n{M}")
print(f"  shape: {M.shape}")   # (2, 3) — 2 rows, 3 columns

# --- Specifying dtype explicitly ---
# In ML, float32 is standard (saves memory vs float64, GPUs prefer it)
W = np.array([[1, 2], [3, 4]], dtype=np.float32)
print(f"\nWith float32 dtype:\n{W}, dtype={W.dtype}")

# --- np.zeros and np.ones ---
# Shape is passed as a TUPLE
zeros = np.zeros((3, 4))          # 3×4 matrix of 0.0
ones  = np.ones((2, 5))           # 2×5 matrix of 1.0
print(f"\nnp.zeros(3,4):\n{zeros}")
print(f"np.ones(2,5):\n{ones}")

# --- np.full: fill with a constant ---
full = np.full((2, 3), 7.0)
print(f"\nnp.full((2,3), 7.0):\n{full}")

# --- np.eye: identity matrix ---
# THEORY: Identity matrix I satisfies A @ I = A.
# Used in linear algebra derivations, regularization (L2 adds λI).
I = np.eye(4)
print(f"\nnp.eye(4):\n{I}")

# --- np.arange: like Python range() but returns ndarray ---
# np.arange(start, stop, step)
r = np.arange(0, 10, 2)
print(f"\nnp.arange(0,10,2): {r}")

# --- np.linspace: N evenly spaced points between start and stop (inclusive) ---
# Used constantly for plotting loss curves, learning rate schedules, etc.
ls = np.linspace(0, 1, 5)   # 5 points from 0 to 1
print(f"np.linspace(0,1,5): {ls}")

# --- np.random: random array creation ---
# THEORY on Random Initialization:
# Neural network weights must be initialized RANDOMLY (not zeros).
# If all weights are zero, all neurons compute the same gradient — "symmetry
# breaking" is required. Random small values break this symmetry.
#
# np.random.seed(): sets the random seed for reproducibility
# (ALWAYS set a seed in ML experiments so results are reproducible)
np.random.seed(42)

rand_uniform = np.random.rand(2, 3)     # Uniform [0, 1)
rand_normal  = np.random.randn(2, 3)    # Standard Normal: mean=0, std=1
rand_int     = np.random.randint(0, 10, size=(2, 4))  # Integers in [0, 10)
print(f"\nrandom uniform (2,3):\n{rand_uniform}")
print(f"random normal  (2,3):\n{rand_normal}")
print(f"random int     (2,4):\n{rand_int}")

# Controlling distribution for weight initialization:
# Xavier init: weights ~ N(0, sqrt(2 / (fan_in + fan_out)))
fan_in, fan_out = 64, 32
std = np.sqrt(2.0 / (fan_in + fan_out))
W_xavier = np.random.randn(fan_in, fan_out) * std
print(f"\nXavier init weight matrix shape: {W_xavier.shape}, std≈{W_xavier.std():.4f}")


# =============================================================================
# SECTION 3 — SHAPES, DIMENSIONS, RESHAPING
# =============================================================================
#
# THEORY:
# Shape is EVERYTHING in NumPy and ML. A mismatch in shapes = runtime error.
# You must develop an instinct for what shape arrays are at every step.
#
# KEY INSIGHT: Data flows through ML pipelines as tensors. Understanding
# how shapes transform at each layer is what separates good engineers
# from confused ones.
#
# Shape vocabulary:
#   (n,)         — 1D, a flat vector of n elements
#   (m, n)       — 2D, m rows × n columns (matrix)
#   (batch, m, n)— 3D, a batch of batch matrices
#
# Reshaping NEVER copies data (unless forced) — it just changes the
# "view" (metadata) of how to interpret the same contiguous memory block.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 3 — Shapes, Dimensions, Reshaping")
print("=" * 60)

a = np.arange(12)    # [0, 1, 2, ..., 11]
print(f"\nOriginal: {a}, shape={a.shape}")   # (12,)

# reshape: MUST keep total elements constant (12 = 3×4 = 2×6 = 12×1, etc.)
b = a.reshape(3, 4)
print(f"\nreshaped to (3,4):\n{b}")

c = a.reshape(2, 2, 3)
print(f"\nreshaped to (2,2,3):\n{c}")

# Using -1: let NumPy calculate one dimension automatically
# Very common pattern: flatten a batch for a fully-connected layer
d = a.reshape(4, -1)     # -1 → 12/4 = 3
print(f"\nreshaped (4,-1) → shape={d.shape}:\n{d}")

# Flatten: collapse all dimensions into 1D
flat = b.flatten()       # ALWAYS returns a copy
ravel = b.ravel()        # returns a VIEW when possible (prefer for performance)
print(f"\nflatten: {flat}")
print(f"ravel  : {ravel}")

# Verify they are different objects in memory
print(f"flatten is a copy: {not np.shares_memory(b, flat)}")
print(f"ravel is a view  : {np.shares_memory(b, ravel)}")

# --- Adding / removing dimensions ---
# CRITICAL PATTERN IN ML: adding a batch dimension or channel dimension
v = np.array([1, 2, 3])          # shape (3,)
v_row = v[np.newaxis, :]          # shape (1, 3) — row vector
v_col = v[:, np.newaxis]          # shape (3, 1) — column vector
print(f"\nv shape      : {v.shape}")
print(f"v_row shape  : {v_row.shape}")
print(f"v_col shape  : {v_col.shape}")

# np.expand_dims is the explicit version (more readable in production code)
v_batch = np.expand_dims(v, axis=0)   # same as v[np.newaxis,:]
print(f"expand_dims  : {v_batch.shape}")

# np.squeeze: remove all dimensions of size 1
squeezed = np.squeeze(v_row)
print(f"after squeeze: {squeezed.shape}")

# --- Transpose ---
# THEORY: Transpose swaps axes. For 2D: rows ↔ columns.
# In matrix algebra: (AB)^T = B^T A^T
# Critical when computing dot products with mismatched shapes.
M = np.array([[1, 2, 3],
              [4, 5, 6]])      # shape (2, 3)
MT = M.T                        # shape (3, 2)
print(f"\nM shape  : {M.shape}")
print(f"M.T shape: {MT.shape}")
print(f"M.T:\n{MT}")

# --- Stacking arrays ---
# np.vstack — vertical stack (add rows)
# np.hstack — horizontal stack (add columns)
# np.concatenate — general concatenation along any axis
a1 = np.array([[1, 2], [3, 4]])    # (2, 2)
a2 = np.array([[5, 6], [7, 8]])    # (2, 2)
print(f"\nvstack:\n{np.vstack([a1, a2])}")   # (4, 2)
print(f"hstack:\n{np.hstack([a1, a2])}")   # (2, 4)


# =============================================================================
# SECTION 4 — INDEXING: SLICING, BOOLEAN, FANCY
# =============================================================================
#
# THEORY:
# NumPy indexing is POWERFUL. Three kinds:
#
# 1. BASIC SLICING  — works like Python lists, returns a VIEW
#    arr[start:stop:step]
#    Changes to the slice MODIFY the original array.
#    Important: views share memory → efficient.
#
# 2. BOOLEAN INDEXING — use a boolean mask to select elements
#    arr[arr > 5]  returns elements where condition is True
#    Core of data filtering in ML preprocessing.
#
# 3. FANCY INDEXING — pass arrays of indices
#    arr[[0, 2, 4]] selects elements at positions 0, 2, 4
#    Always returns a COPY (not a view).
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 4 — Indexing")
print("=" * 60)

# ---- Basic Slicing ----
a = np.arange(10)    # [0 1 2 3 4 5 6 7 8 9]
print(f"\nArray: {a}")
print(f"a[2:7]     : {a[2:7]}")       # [2 3 4 5 6]
print(f"a[::2]     : {a[::2]}")       # [0 2 4 6 8] (every 2nd)
print(f"a[::-1]    : {a[::-1]}")      # reverse

# 2D slicing
M = np.array([[1,  2,  3,  4],
              [5,  6,  7,  8],
              [9, 10, 11, 12]])   # shape (3, 4)
print(f"\nMatrix M:\n{M}")
print(f"M[0, :]     (first row)    : {M[0, :]}")
print(f"M[:, 1]     (second col)   : {M[:, 1]}")
print(f"M[1:, 2:]   (sub-matrix)   :\n{M[1:, 2:]}")
print(f"M[0, 0]     (top-left)     : {M[0, 0]}")
print(f"M[-1, -1]   (bottom-right) : {M[-1, -1]}")

# View vs Copy proof
row_view = M[0, :]     # VIEW
row_view[0] = 999
print(f"\nAfter modifying view, M[0,0] = {M[0,0]}")  # M is changed!
M[0, 0] = 1            # restore

# ---- Boolean Indexing ----
# THEORY: A boolean mask is an array of True/False with the same shape.
# arr[mask] returns elements where mask is True.
# This is how you filter outliers, select positive predictions, etc.
data = np.array([3, -1, 7, -4, 2, 9, -5, 6])
print(f"\ndata: {data}")

mask = data > 0
print(f"mask (data > 0): {mask}")
print(f"data[mask]      : {data[mask]}")    # [3 7 2 9 6]

# Set negatives to 0 (ReLU activation!)
data_relu = data.copy()
data_relu[data_relu < 0] = 0
print(f"ReLU applied    : {data_relu}")

# Compound conditions — use & (and), | (or), ~ (not), NOT Python's and/or
scores = np.array([55, 72, 88, 45, 91, 63])
print(f"\nscores: {scores}")
print(f"60 < score < 80 : {scores[(scores > 60) & (scores < 80)]}")

# Boolean indexing on 2D
M2 = np.array([[1, 2, 3],
               [4, 5, 6],
               [7, 8, 9]])
print(f"\nElements > 5 in M2: {M2[M2 > 5]}")   # flattened result

# ---- Fancy Indexing ----
# THEORY: Pass an array of indices to select specific elements.
# Unlike slicing, fancy indexing always returns a COPY.
# Used constantly: selecting a mini-batch, gathering predictions, etc.
arr = np.array([10, 20, 30, 40, 50, 60])
indices = np.array([0, 2, 4])
print(f"\narr         : {arr}")
print(f"arr[[0,2,4]]: {arr[indices]}")    # [10 30 50]

# 2D fancy indexing: select specific rows
M3 = np.array([[1, 2, 3],
               [4, 5, 6],
               [7, 8, 9],
               [10,11,12]])
row_idx = np.array([0, 2, 3])
print(f"\nSelected rows [0,2,3]:\n{M3[row_idx]}")

# Select specific (row, col) pairs — e.g., gather class scores
# M3[i, j] for each pair
rows = np.array([0, 1, 2])
cols = np.array([2, 0, 1])
print(f"Diagonal-like gather: {M3[rows, cols]}")   # M3[0,2], M3[1,0], M3[2,1]


# =============================================================================
# SECTION 5 — VECTORIZED OPERATIONS
# =============================================================================
#
# THEORY:
# "Vectorization" means replacing explicit Python loops with NumPy operations
# that execute the loop at the C/Fortran level — orders of magnitude faster.
#
# ALL arithmetic operators (+, -, *, /, **) on NumPy arrays are ELEMENT-WISE.
# There is no loop in your Python code — NumPy calls optimized BLAS/LAPACK.
#
# The fundamental rule: operations between arrays require COMPATIBLE shapes.
# This is where Broadcasting comes in (Section 8).
#
# In ML, vectorization means:
#   - Computing loss across the entire dataset in one line
#   - Applying activation functions to all neurons at once
#   - Updating all weights in one step
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 5 — Vectorized Operations")
print("=" * 60)

a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([10.0, 20.0, 30.0, 40.0])

# Element-wise arithmetic
print(f"\na      : {a}")
print(f"b      : {b}")
print(f"a + b  : {a + b}")
print(f"a * b  : {a * b}")
print(f"a ** 2 : {a ** 2}")
print(f"b / a  : {b / a}")

# Scalar operations broadcast to every element
print(f"a * 3  : {a * 3}")
print(f"a + 5  : {a + 5}")

# Universal functions (ufuncs): element-wise functions highly optimized
print(f"\nnp.sqrt(a) : {np.sqrt(a)}")
print(f"np.exp(a)  : {np.exp(a)}")
print(f"np.log(b)  : {np.log(b)}")
print(f"np.abs(np.array([-3, -1, 2, -4])): {np.abs(np.array([-3,-1,2,-4]))}")

# Common ML activations implemented via ufuncs:
def sigmoid(x):
    # THEORY: σ(x) = 1 / (1 + e^(-x))
    # Maps any real number to (0, 1). Used in binary classification output.
    return 1.0 / (1.0 + np.exp(-x))

def relu(x):
    # THEORY: ReLU(x) = max(0, x)
    # Most common hidden layer activation. Avoids vanishing gradient.
    return np.maximum(0, x)

def softmax(x):
    # THEORY: softmax(x_i) = e^(x_i) / sum(e^(x_j))
    # Converts a vector of scores into a probability distribution.
    # The subtraction of max(x) is for NUMERICAL STABILITY (prevents overflow).
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"\nz          : {z}")
print(f"sigmoid(z) : {np.round(sigmoid(z), 4)}")
print(f"relu(z)    : {relu(z)}")
print(f"softmax(z) : {np.round(softmax(z), 4)}")
print(f"softmax sums to: {softmax(z).sum():.6f}")  # Should be 1.0

# Comparison operators return boolean arrays
print(f"\na > 2  : {a > 2}")
print(f"a == 3 : {a == 3}")


# =============================================================================
# SECTION 6 — AGGREGATIONS & STATISTICAL FUNCTIONS
# =============================================================================
#
# THEORY:
# Aggregations reduce an array (or along an axis) to a scalar or smaller array.
#
# The AXIS parameter is crucial:
#   axis=0 → reduce ACROSS rows (collapse rows, one result per column)
#   axis=1 → reduce ACROSS columns (collapse cols, one result per row)
#   no axis → reduce everything to a single scalar
#
# Visual for a (3,4) matrix:
#   axis=0: ↓ collapses rows → result is (4,)
#   axis=1: → collapses cols → result is (3,)
#
# In ML:
#   - Mean/std across dataset for normalization
#   - Sum along class axis for softmax
#   - argmax to get predicted class index
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 6 — Aggregations & Statistics")
print("=" * 60)

data = np.array([[4, 8, 1, 6],
                 [2, 9, 3, 7],
                 [5, 0, 4, 8]])   # shape (3, 4)
print(f"\ndata:\n{data}")

# Global aggregations
print(f"\nnp.sum(data)       : {np.sum(data)}")      # sum of all 12 elements
print(f"np.mean(data)      : {np.mean(data)}")
print(f"np.std(data)       : {np.std(data):.4f}")
print(f"np.var(data)       : {np.var(data):.4f}")
print(f"np.min(data)       : {np.min(data)}")
print(f"np.max(data)       : {np.max(data)}")
print(f"np.median(data)    : {np.median(data)}")

# Axis-wise aggregations
print(f"\nnp.sum(data, axis=0)  : {np.sum(data, axis=0)}")  # sum down each column → (4,)
print(f"np.sum(data, axis=1)  : {np.sum(data, axis=1)}")  # sum across each row → (3,)
print(f"np.mean(data, axis=0) : {np.mean(data, axis=0)}")
print(f"np.max(data, axis=1)  : {np.max(data, axis=1)}")

# argmax / argmin: INDEX of the max/min element
print(f"\nnp.argmax(data, axis=1): {np.argmax(data, axis=1)}")  # which column has max in each row
# In classification: argmax of output logits = predicted class

# keepdims: preserve the reduced dimension as size 1
# Critical for broadcasting after aggregation
mean_col = np.mean(data, axis=0, keepdims=True)   # shape (1, 4) not (4,)
print(f"\nmean axis=0 keepdims: shape={mean_col.shape}, values={mean_col}")

# Practical ML pattern: Z-score normalization (standardize features)
# THEORY: Z = (X - mean) / std
# This transforms data to have mean=0, std=1.
# Neural networks train faster and more stably on normalized data.
X = np.array([[1.0, 200.0, 0.5],
              [2.0, 150.0, 0.8],
              [3.0, 180.0, 0.3],
              [4.0, 220.0, 0.9]])   # 4 samples, 3 features
mean = np.mean(X, axis=0)           # (3,) — mean of each feature
std  = np.std(X, axis=0)            # (3,) — std of each feature
X_normalized = (X - mean) / std     # Broadcasting handles shape automatically
print(f"\nOriginal X:\n{X}")
print(f"Mean per feature : {mean}")
print(f"Std per feature  : {std}")
print(f"Normalized X:\n{X_normalized.round(3)}")
print(f"Verify mean≈0: {X_normalized.mean(axis=0).round(6)}")
print(f"Verify std≈1 : {X_normalized.std(axis=0).round(6)}")

# Sorting
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
print(f"\nOriginal : {arr}")
print(f"Sorted   : {np.sort(arr)}")
print(f"Argsort  : {np.argsort(arr)}")  # indices that would sort it

# Cumulative operations
print(f"cumsum   : {np.cumsum(arr)}")

# Percentiles (useful for outlier detection)
print(f"25th percentile: {np.percentile(arr, 25)}")
print(f"75th percentile: {np.percentile(arr, 75)}")


# =============================================================================
# SECTION 7 — LINEAR ALGEBRA
# =============================================================================
#
# THEORY (CRITICAL FOR ML):
# Almost everything in ML is linear algebra:
#   - Neural network forward pass: Z = W @ X + b
#   - PCA: eigendecomposition of covariance matrix
#   - Least squares regression: (X^T X)^{-1} X^T y
#   - Attention mechanism: Q @ K^T / sqrt(d_k)
#
# numpy.linalg contains all the heavy machinery.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 7 — Linear Algebra")
print("=" * 60)

# ---- Dot Product ----
# THEORY: For vectors u, v: u·v = Σ(u_i * v_i) = |u||v|cos(θ)
# Geometric meaning: measures how much two vectors "align."
# In ML: similarity scores, attention weights, neuron activations.
u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, 5.0, 6.0])
dot = np.dot(u, v)      # 1*4 + 2*5 + 3*6 = 32
print(f"\nu · v = {dot}")
# Equivalently:
print(f"using @  : {u @ v}")

# Cosine similarity (measures angle between vectors)
cos_sim = dot / (np.linalg.norm(u) * np.linalg.norm(v))
print(f"cosine similarity: {cos_sim:.4f}")

# ---- Matrix Multiplication ----
# THEORY: (m×k) @ (k×n) = (m×n)
# The INNER dimensions must match (both = k).
# This is the MOST IMPORTANT operation in deep learning.
# Every dense layer: output = W @ input + bias
A = np.array([[1, 2],
              [3, 4],
              [5, 6]])   # (3, 2)
B = np.array([[7,  8,  9],
              [10, 11, 12]])  # (2, 3)
C = A @ B     # (3, 2) @ (2, 3) → (3, 3)
print(f"\nA @ B = (3×2) @ (2×3) = (3×3):\n{C}")

# Verify manually: C[0,0] = A[0,:] · B[:,0] = 1*7 + 2*10 = 27
print(f"C[0,0] = {C[0,0]} (should be 1*7 + 2*10 = 27)")

# ---- Transpose ----
# Already covered in Section 3, but key identity: (AB)^T = B^T A^T
print(f"\n(A @ B)^T shape: {C.T.shape}")

# ---- Inverse ----
# THEORY: A^{-1} is the matrix such that A @ A^{-1} = I
# ONLY square matrices can have an inverse.
# A matrix is invertible iff det(A) ≠ 0.
# In practice: AVOID explicit inverses — use np.linalg.solve instead.
# Direct inverse is numerically unstable and computationally expensive.
A2 = np.array([[2.0, 1.0],
               [5.0, 3.0]])
A2_inv = np.linalg.inv(A2)
print(f"\nA2:\n{A2}")
print(f"A2_inv:\n{A2_inv}")
print(f"A2 @ A2_inv (should be I):\n{np.round(A2 @ A2_inv, 10)}")

# Better way: solving linear system Ax = b
# THEORY: Instead of x = A^{-1} b, use Gaussian elimination: np.linalg.solve
b_vec = np.array([4.0, 11.0])
x = np.linalg.solve(A2, b_vec)
print(f"\nSolve A2 @ x = [4, 11]:")
print(f"x = {x}")
print(f"Verify A2 @ x = {A2 @ x}")   # Should be [4, 11]

# ---- Determinant ----
# THEORY: det(A) measures how much A scales volumes.
# det = 0 → matrix is singular (not invertible, rows are linearly dependent).
print(f"\ndet(A2) = {np.linalg.det(A2):.4f}")

# ---- Norms ----
# THEORY: Norms measure the "size" of a vector or matrix.
# L2 norm (Euclidean): ||v||_2 = sqrt(Σ v_i²)
# L1 norm (Manhattan): ||v||_1 = Σ |v_i|
# Frobenius norm (matrix): ||A||_F = sqrt(Σ A_ij²)
# Used in: regularization (L1/L2), gradient clipping, convergence checks.
v = np.array([3.0, 4.0])
print(f"\nv = {v}")
print(f"L2 norm: {np.linalg.norm(v):.4f}")         # 5.0 (3-4-5 triangle)
print(f"L1 norm: {np.linalg.norm(v, ord=1):.4f}")  # 7.0
print(f"Inf norm: {np.linalg.norm(v, ord=np.inf):.4f}")  # max(|3|,|4|) = 4

M_norm = np.array([[1.0, 2.0], [3.0, 4.0]])
print(f"Frobenius norm of M: {np.linalg.norm(M_norm):.4f}")  # sqrt(1+4+9+16)=sqrt(30)

# ---- Eigenvalues & Eigenvectors ----
# THEORY: For a square matrix A, eigenvalues λ and eigenvectors v satisfy:
#   A @ v = λ * v
# The eigenvector v is ONLY scaled by A — its DIRECTION doesn't change.
# Applications:
#   PCA: eigenvectors of covariance matrix = principal components
#   PageRank: dominant eigenvector of transition matrix
#   Stability analysis of dynamical systems
# Note: eigenvalues may be complex even for real matrices.
A_eig = np.array([[4.0, 2.0],
                  [1.0, 3.0]])
eigenvalues, eigenvectors = np.linalg.eig(A_eig)
print(f"\nA_eig:\n{A_eig}")
print(f"Eigenvalues    : {eigenvalues}")
print(f"Eigenvectors (columns):\n{eigenvectors}")

# Verify: A @ v = λ * v for first eigenpair
λ0 = eigenvalues[0]
v0 = eigenvectors[:, 0]   # Note: eigenvectors are COLUMNS
print(f"\nVerify A @ v0 = λ0 * v0:")
print(f"A @ v0  : {A_eig @ v0}")
print(f"λ0 * v0 : {λ0 * v0}")

# For symmetric matrices (covariance matrices), use eigh — more stable
cov = np.array([[3.0, 1.0],
                [1.0, 2.0]])
eig_vals, eig_vecs = np.linalg.eigh(cov)  # 'h' = Hermitian/symmetric
print(f"\nSymmetric eigh eigenvalues: {eig_vals}")

# ---- Singular Value Decomposition (SVD) ----
# THEORY: SVD decomposes ANY matrix A into:
#   A = U @ Σ @ V^T
#   where:
#     U (m×m): left singular vectors — "output space" basis
#     Σ (m×n): diagonal matrix of singular values (non-negative)
#     V^T (n×n): right singular vectors — "input space" basis
#
# Singular values represent the "importance" of each component.
# Applications:
#   - Dimensionality reduction (truncated SVD = low-rank approximation)
#   - Collaborative filtering (recommender systems)
#   - Solving least-squares problems
#   - Image compression
#   - Pseudo-inverse of non-square matrices
#
# Relationship to eigendecomposition:
#   Singular values of A = sqrt of eigenvalues of A^T A
M_svd = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])   # (2, 3) — non-square
U, S, VT = np.linalg.svd(M_svd, full_matrices=True)
print(f"\nSVD of M (2×3):")
print(f"U  shape: {U.shape}")    # (2, 2)
print(f"S  (singular values): {S}")   # only 2 singular values for (2,3) matrix
print(f"VT shape: {VT.shape}")   # (3, 3)

# Reconstruct M from SVD (verify correctness)
# Need to expand S to a (2,3) diagonal matrix
Sigma = np.zeros((2, 3))
Sigma[:2, :2] = np.diag(S)
M_reconstructed = U @ Sigma @ VT
print(f"Reconstructed M:\n{np.round(M_reconstructed, 6)}")

# Low-rank approximation: keep only k largest singular values
# THEORY: This is the BEST rank-k approximation of M in Frobenius norm sense.
k = 1
U_k = U[:, :k]
S_k = S[:k]
VT_k = VT[:k, :]
M_approx = U_k * S_k @ VT_k   # equivalent to U_k @ np.diag(S_k) @ VT_k
print(f"\nRank-1 approximation:\n{np.round(M_approx, 4)}")

# ---- Matrix Rank ----
print(f"\nRank of M_svd: {np.linalg.matrix_rank(M_svd)}")

# ---- Pseudo-inverse (Moore-Penrose) ----
# THEORY: For non-square or singular matrices, the regular inverse doesn't exist.
# The pseudo-inverse A^+ gives the least-squares solution to Ax ≈ b.
# In linear regression: θ = (X^T X)^{-1} X^T y = X^+ y
A_rect = np.array([[1.0, 2.0],
                   [3.0, 4.0],
                   [5.0, 6.0]])   # (3, 2) — overdetermined system
A_pinv = np.linalg.pinv(A_rect)
print(f"\nPseudo-inverse of (3×2) matrix, shape: {A_pinv.shape}")  # (2, 3)


# =============================================================================
# SECTION 8 — BROADCASTING
# =============================================================================
#
# THEORY:
# Broadcasting is NumPy's mechanism for performing operations on arrays
# of DIFFERENT shapes without copying data.
#
# Broadcasting Rules (applied from TRAILING dimensions):
# 1. If arrays have different ndim, prepend 1s to the smaller shape.
#    e.g., (3,) becomes (1,3) when compared to (4,3)
# 2. Dimensions are compatible if they are EQUAL or ONE of them is 1.
# 3. Dimension of size 1 is "stretched" to match the other.
#
# Example:
#   (3, 4) + (4,)
#   Step 1: (4,) → (1, 4)
#   Step 2: (1, 4) → stretched to (3, 4)
#   Result: (3, 4) ✅
#
# Example of INCOMPATIBLE:
#   (3, 4) + (3,)
#   Step 1: (3,) → (1, 3)
#   Step 2: (1,3) cannot stretch to (3,4) — last dims 3 ≠ 4 → ERROR ❌
#
# Memory: Broadcasting does NOT actually copy data — it's a virtual expansion.
# This makes it highly memory-efficient.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 8 — Broadcasting")
print("=" * 60)

# Case 1: scalar + array
a = np.array([1, 2, 3])
print(f"\na + 10 = {a + 10}")   # 10 treated as shape () → broadcast to (3,)

# Case 2: (3,4) + (4,) — most common in ML
M = np.ones((3, 4))
row = np.array([1.0, 2.0, 3.0, 4.0])    # shape (4,)
result = M + row                          # row broadcast to (3,4)
print(f"\n(3,4) + (4,):\n{result}")

# Case 3: (3,1) + (1,4) → (3,4) — outer product style
col = np.array([[10.0], [20.0], [30.0]])  # shape (3,1)
row2 = np.array([[1.0, 2.0, 3.0, 4.0]])  # shape (1,4)
outer = col + row2                         # (3,4)
print(f"\n(3,1) + (1,4) → (3,4):\n{outer}")

# Case 4: Common ML use — subtracting mean from each feature (normalization)
X = np.array([[1.0, 200.0],
              [2.0, 150.0],
              [3.0, 180.0]])   # (3, 2) dataset: 3 samples, 2 features
mu = X.mean(axis=0)            # (2,) — mean of each feature
X_centered = X - mu            # (3,2) - (2,) → broadcast → (3,2) ✓
print(f"\nX centered:\n{X_centered}")

# Case 5: Computing pairwise L2 distances (used in KNN, k-means)
# THEORY: ||x_i - x_j||² = ||x_i||² + ||x_j||² - 2 x_i · x_j
# This can be computed for ALL pairs at once using broadcasting
X_pts = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [2.0, 2.0]])   # 3 points in 2D
# ||x_i||²: shape (3,)
sq_norms = np.sum(X_pts ** 2, axis=1)   # shape (3,)
# Pairwise: (3,1) + (1,3) - 2*(3,3) → (3,3)
dists_sq = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2 * (X_pts @ X_pts.T)
dists = np.sqrt(np.maximum(dists_sq, 0))   # numerical safety: clamp negatives
print(f"\nPairwise L2 distances:\n{dists.round(4)}")

# Verify: distance from point 0 to point 1 = sqrt(1+1) ≈ 1.414
print(f"dist[0,1] should be √2 ≈ 1.414: {dists[0,1]:.4f}")

# --- Broadcasting shape compatibility table ---
print("\n--- Shape Compatibility Quick Reference ---")
tests = [
    ((3, 4), (4,),    True,  "(3,4) + (4,)    → (3,4)"),
    ((3, 4), (3, 1),  True,  "(3,4) + (3,1)   → (3,4)"),
    ((3, 4), (1, 4),  True,  "(3,4) + (1,4)   → (3,4)"),
    ((3, 4), (3,),    False, "(3,4) + (3,)     → ERROR"),
    ((5, 1, 4), (3, 4), True, "(5,1,4)+(3,4)  → (5,3,4)"),
]
for s1, s2, ok, desc in tests:
    status = "✅" if ok else "❌"
    print(f"  {status} {desc}")


# =============================================================================
# SECTION 9 — PRACTICAL PATTERNS
# =============================================================================
#
# These are patterns you'll write repeatedly in ML code.
# Study them until they feel automatic.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 9 — Practical ML Patterns")
print("=" * 60)

# Pattern 1: Mini-batch sampling
# Randomly select B indices from a dataset of N samples
np.random.seed(0)
N = 1000   # dataset size
B = 32     # batch size
idx = np.random.choice(N, size=B, replace=False)   # B unique indices
print(f"\nMini-batch indices (first 5): {idx[:5]}")

# Pattern 2: One-hot encoding
# THEORY: Convert class labels [0,1,2,...,C-1] to binary vectors
# Class 2 in 4 classes → [0, 0, 1, 0]
def one_hot(labels, num_classes):
    N = len(labels)
    oh = np.zeros((N, num_classes))
    oh[np.arange(N), labels] = 1.0
    return oh

labels = np.array([0, 2, 1, 3, 2])
OH = one_hot(labels, 4)
print(f"\nLabels    : {labels}")
print(f"One-hot:\n{OH}")

# Pattern 3: Cross-entropy loss
# THEORY: L = -Σ y_i * log(ŷ_i)
# where y is the true one-hot label, ŷ is the predicted probability.
# This is the standard loss for classification.
def cross_entropy(y_pred_proba, y_true_onehot, eps=1e-9):
    # Clip to avoid log(0)
    y_pred_proba = np.clip(y_pred_proba, eps, 1 - eps)
    return -np.mean(np.sum(y_true_onehot * np.log(y_pred_proba), axis=1))

# Simulate predictions (after softmax)
np.random.seed(1)
y_pred = softmax(np.random.randn(5, 4))   # 5 samples, 4 classes
y_true = one_hot(labels, 4)
loss = cross_entropy(y_pred, y_true)
print(f"\nCross-entropy loss: {loss:.4f}")

# Pattern 4: Vectorized dot-product forward pass
# Simulating one dense layer: Z = X @ W.T + b
np.random.seed(42)
n_samples, n_features, n_neurons = 10, 5, 3
X_layer = np.random.randn(n_samples, n_features)
W_layer = np.random.randn(n_neurons, n_features) * 0.1
b_layer = np.zeros(n_neurons)
Z = X_layer @ W_layer.T + b_layer   # (10,5)@(5,3)+(3,) → (10,3)
A_layer = relu(Z)
print(f"\nForward pass: X({X_layer.shape}) → Z({Z.shape}) → A({A_layer.shape})")

# Pattern 5: Clip gradients to prevent exploding gradients
# THEORY: During backprop, gradients can grow exponentially (deep nets / RNNs).
# Gradient clipping: if ||grad|| > threshold, scale grad down.
grad = np.random.randn(100) * 50   # large gradients
clip_threshold = 1.0
grad_norm = np.linalg.norm(grad)
if grad_norm > clip_threshold:
    grad_clipped = grad * (clip_threshold / grad_norm)
else:
    grad_clipped = grad
print(f"\nGradient norm before clip: {grad_norm:.2f}")
print(f"Gradient norm after clip : {np.linalg.norm(grad_clipped):.4f}")

# Pattern 6: Efficient matrix ops — avoid loops!
# BAD (slow): computing column means with a loop
A_big = np.random.randn(1000, 100)
import time
t0 = time.time()
slow_means = [A_big[:, j].mean() for j in range(100)]
t1 = time.time()
fast_means = A_big.mean(axis=0)
t2 = time.time()
print(f"\nLoop  time: {(t1-t0)*1000:.3f} ms")
print(f"NumPy time: {(t2-t1)*1000:.3f} ms")
print(f"Speedup   : {(t1-t0)/(t2-t1):.1f}x")

print("\n" + "=" * 60)
print("NUMPY MASTERFILE COMPLETE")
print("=" * 60)
print("""
CHECKLIST — NumPy Phase 1 Done When:
  [ ] Arrays: create, inspect shape/dtype, manipulate dimensions
  [ ] Indexing: slice 2D arrays, apply boolean masks, fancy-index rows
  [ ] Vectorized ops: no loops for element-wise math
  [ ] Aggregations: sum/mean/std along axes, keepdims
  [ ] Linear Algebra: dot, matmul, inv, eig, SVD
  [ ] Broadcasting: know the rules, predict output shapes
  [ ] ML Patterns: normalization, one-hot, softmax, forward pass
""")
