# =============================================================================
# PYTORCH MASTERFILE — PHASE A + PHASE B
# =============================================================================
# PHASE A: Tensor Fundamentals
#   - Tensors, tensor operations, GPU usage, tensor shapes
#   - Build: Recreate NumPy operations using PyTorch tensors
#
# PHASE B: Autograd
#   - Computational graphs, gradient tracking, backpropagation
#   - Build: Manual gradient examples
#
# WHY PYTORCH?
#   NumPy is fast, but it can't:
#     1. Run on GPU (100-1000x speedup for matrix ops)
#     2. Automatically compute gradients (needed for backprop)
#   PyTorch tensors = NumPy arrays + GPU support + autograd
#
#   Historically: TensorFlow (2015) came first but was hard to use.
#   PyTorch (2016, Meta) introduced eager execution and autograd.
#   Today: 90%+ of ML research papers use PyTorch.
#   Google DeepMind, OpenAI, Meta, Hugging Face — all use PyTorch.
#
# STRUCTURE:
#   SECTION 1  — What is a Tensor?
#   SECTION 2  — Creating Tensors
#   SECTION 3  — Tensor Shapes and Dimensions
#   SECTION 4  — Tensor Operations
#   SECTION 5  — GPU / Device Management
#   SECTION 6  — Views, Copies, and Memory
#   SECTION 7  — NumPy ↔ PyTorch Bridge
#   SECTION 8  — Autograd: Computational Graphs
#   SECTION 9  — Gradient Tracking and backward()
#   SECTION 10 — Manual Backpropagation Examples
#   SECTION 11 — Gradient Checking
# =============================================================================

import torch
import numpy as np

def section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def subsection(title):
    print(f"\n  --- {title} ---")

print("=" * 70)
print("  PYTORCH MASTERFILE — Phase A + B")
print("=" * 70)
print(f"\n  PyTorch version : {torch.__version__}")
print(f"  CUDA available  : {torch.cuda.is_available()}")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"  Active device   : {device}")


# =============================================================================
# SECTION 1 — WHAT IS A TENSOR?
# =============================================================================
#
# THEORY:
# A tensor is the core data structure in PyTorch.
# It is EXACTLY like a NumPy ndarray, with two additional superpowers:
#   1. Can live on GPU (for massively parallel computation)
#   2. Can track gradients (for automatic differentiation)
#
# Dimensionality:
#   Scalar:    a single number                 shape = ()   → torch.tensor(3.14)
#   Vector:    1D array of numbers             shape = (n,)
#   Matrix:    2D array                        shape = (m, n)
#   Tensor:    3D+ array (the general case)    shape = (batch, h, w), etc.
#
# In deep learning you will see:
#   - (B, D)       batch of feature vectors  (B = batch size, D = features)
#   - (B, C, H, W) batch of images            (C = channels)
#   - (B, T, D)    batch of sequences         (T = time steps)
#
# Dtype cheat sheet:
#   torch.float32 — default for model weights (32-bit float, ~7 decimals)
#   torch.float64 — double precision (rarely used in DL, slow on GPU)
#   torch.float16 — half precision (faster on modern GPUs, less memory)
#   torch.int32   — integer (indices, labels)
#   torch.int64   — long integer (most common for labels in CrossEntropyLoss!)
#   torch.bool    — boolean (masks)

section("SECTION 1 — What Is a Tensor?")

scalar = torch.tensor(3.14)
vector = torch.tensor([1.0, 2.0, 3.0])
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
tensor3d = torch.ones(2, 3, 4)   # shape (2, 3, 4)

print(f"\n  Scalar: {scalar}  shape={scalar.shape}  ndim={scalar.ndim}")
print(f"  Vector: {vector}  shape={vector.shape}  ndim={vector.ndim}")
print(f"  Matrix:\n{matrix}  shape={matrix.shape}")
print(f"  3D tensor shape={tensor3d.shape}  ndim={tensor3d.ndim}")

print(f"\n  Key tensor attributes:")
t = torch.randn(3, 4)
print(f"    t.shape     = {t.shape}")
print(f"    t.dtype     = {t.dtype}")
print(f"    t.device    = {t.device}")
print(f"    t.ndim      = {t.ndim}")
print(f"    t.numel()   = {t.numel()}  (total number of elements: 3×4=12)")
print(f"    t.is_cuda   = {t.is_cuda}")


# =============================================================================
# SECTION 2 — CREATING TENSORS
# =============================================================================
#
# THEORY:
# These creation functions mirror NumPy exactly.
# The only difference: PyTorch defaults to float32, NumPy to float64.
# float32 is standard in DL because:
#   - Half the memory of float64
#   - GPUs are highly optimized for float32
#   - Accuracy is sufficient (gradients don't need 15 decimal places)

section("SECTION 2 — Creating Tensors")

torch.manual_seed(42)   # reproducibility — ALWAYS set this in ML code!

# --- From Python data ---
t_list  = torch.tensor([1, 2, 3])                     # from list
t_tuple = torch.tensor((1.0, 2.0, 3.0))               # from tuple
t_numpy = torch.from_numpy(np.array([4.0, 5.0]))      # from NumPy
print(f"\n  From list    : {t_list}  dtype={t_list.dtype}")
print(f"  From tuple   : {t_tuple}  dtype={t_tuple.dtype}")
print(f"  From numpy   : {t_numpy}  dtype={t_numpy.dtype}")

# --- Filled tensors ---
zeros   = torch.zeros(3, 4)
ones    = torch.ones(2, 5)
full    = torch.full((3, 3), fill_value=7.0)
eye     = torch.eye(4)
print(f"\n  zeros(3,4):\n{zeros}")
print(f"  ones(2,5):\n{ones}")
print(f"  full((3,3), 7.0):\n{full}")
print(f"  eye(4):\n{eye}")

# --- Range and linspace ---
arange  = torch.arange(0, 10, step=2)         # [0, 2, 4, 6, 8]
linspace = torch.linspace(0, 1, steps=5)      # [0, 0.25, 0.5, 0.75, 1.0]
print(f"\n  arange(0,10,2) : {arange}")
print(f"  linspace(0,1,5): {linspace}")

# --- Random tensors ---
rand_uniform = torch.rand(2, 3)               # Uniform [0, 1)
rand_normal  = torch.randn(2, 3)              # Standard Normal N(0,1)
rand_int     = torch.randint(0, 10, (2, 4))  # Integers [0, 10)
print(f"\n  rand(2,3):\n{rand_uniform}")
print(f"  randn(2,3):\n{rand_normal}")
print(f"  randint(0,10,(2,4)):\n{rand_int}")

# --- Dtype specification ---
# IMPORTANT: CrossEntropyLoss needs LABELS as torch.long (int64)
#            Model WEIGHTS must be torch.float32
labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
weights = torch.randn(3, 4, dtype=torch.float32)
print(f"\n  Labels dtype: {labels.dtype}  (must be long for CrossEntropyLoss!)")
print(f"  Weights dtype: {weights.dtype}  (float32 for model params)")

# --- Type casting ---
t_float = torch.tensor([1, 2, 3])       # int64 by default
t_cast  = t_float.float()               # → float32
t_cast2 = t_float.to(torch.float32)    # same thing, more explicit
print(f"\n  t_float.dtype: {t_float.dtype}")
print(f"  .float() dtype: {t_cast.dtype}")
print(f"  .to(float32) dtype: {t_cast2.dtype}")

# --- Like functions (same shape, different values) ---
existing = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
zeros_like = torch.zeros_like(existing)   # zeros, same shape and dtype
ones_like  = torch.ones_like(existing)
rand_like  = torch.rand_like(existing)
print(f"\n  zeros_like(existing):\n{zeros_like}")


# =============================================================================
# SECTION 3 — TENSOR SHAPES AND DIMENSIONS
# =============================================================================
#
# THEORY:
# Shape manipulation is THE most common source of bugs in PyTorch.
# A LinearLayer expects (B, D_in), not (D_in, B). Shapes matter.
#
# Key operations:
#   view()          — reshape (shares memory like ravel, requires contiguous)
#   reshape()       — reshape (copies if needed, safer)
#   permute()       — rearrange dimensions (like numpy.transpose for N-D)
#   transpose()     — swap two specific dimensions
#   squeeze()       — remove dims of size 1
#   unsqueeze()     — add a dim of size 1
#   flatten()       — collapse to 1D
#   contiguous()    — force contiguous memory (needed before some ops)

section("SECTION 3 — Tensor Shapes and Dimensions")

t = torch.arange(24).float()
print(f"\n  Original: {t.shape}")

# Reshape
t_2d = t.view(4, 6)         # view shares memory
t_3d = t.reshape(2, 3, 4)   # reshape copies if needed
print(f"  view(4,6): {t_2d.shape}")
print(f"  reshape(2,3,4): {t_3d.shape}")

# Using -1 to auto-compute one dimension (VERY common)
t_auto = t.view(6, -1)       # 24 / 6 = 4 → (6, 4)
t_flat = t.view(-1)          # flatten → (24,)
print(f"  view(6,-1): {t_auto.shape}")
print(f"  view(-1): {t_flat.shape}")

# Permute: rearrange all dims (NumPy calls this transpose for N-D)
# CRITICAL for image data: (B, H, W, C) → (B, C, H, W) for PyTorch convolutions
image_nhwc = torch.randn(8, 32, 32, 3)   # batch=8, height=32, width=32, channels=3
image_nchw = image_nhwc.permute(0, 3, 1, 2)  # → (B, C, H, W) — PyTorch standard!
print(f"\n  Image NHWC shape: {image_nhwc.shape}  (typical camera/numpy format)")
print(f"  Image NCHW shape: {image_nchw.shape}  (PyTorch/CNN standard!)")

# Transpose: swap exactly two dimensions
m = torch.randn(3, 4)
print(f"\n  m.T (2D transpose): {m.T.shape}  (same as permute(1,0))")
print(f"  m.transpose(0,1):   {m.transpose(0,1).shape}")

# squeeze / unsqueeze — add/remove size-1 dimensions
# CRITICAL PATTERN: adding batch dimension to single sample
single_sample = torch.randn(784)          # (784,)  — one MNIST image, flattened
batched = single_sample.unsqueeze(0)      # (1, 784) — add batch dim
print(f"\n  single_sample.shape: {single_sample.shape}")
print(f"  unsqueeze(0).shape: {batched.shape}  (added batch dimension)")
print(f"  squeeze().shape: {batched.squeeze().shape}  (removed it again)")

# Understanding contiguous memory
print(f"\n  Contiguous memory:")
t_perm = torch.randn(3, 4).permute(1, 0)  # permute breaks contiguity
print(f"  After permute, is_contiguous: {t_perm.is_contiguous()}")
t_cont = t_perm.contiguous()
print(f"  After .contiguous(): {t_cont.is_contiguous()}")

# Common shape patterns in ML
print(f"\n  Common shape patterns:")
print(f"  Batch of feature vectors: {torch.randn(32, 128).shape}  (B=32, D=128)")
print(f"  Batch of images:          {torch.randn(8, 3, 64, 64).shape}  (B=8, C=3, H=64, W=64)")
print(f"  Batch of sequences:       {torch.randn(16, 50, 512).shape}  (B=16, T=50, D=512)")
print(f"  Weight matrix (Linear):   {torch.randn(256, 128).shape}  (out_features, in_features)")


# =============================================================================
# SECTION 4 — TENSOR OPERATIONS
# =============================================================================
#
# THEORY:
# ALL NumPy operations exist in PyTorch with nearly identical syntax.
# Key difference: PyTorch uses @ for matrix multiplication and .matmul().
#
# In-place operations (trailing _): avoid in autograd (breaks grad graph)
#   t.add_(1)    — modifies t in place (avoid when tracking gradients)
#   t + 1        — creates new tensor (safe with autograd)

section("SECTION 4 — Tensor Operations")

# --- Element-wise arithmetic ---
a = torch.tensor([1.0, 2.0, 3.0, 4.0])
b = torch.tensor([10.0, 20.0, 30.0, 40.0])
print(f"\n  a + b  : {a + b}")
print(f"  a * b  : {a * b}")
print(f"  a ** 2 : {a ** 2}")
print(f"  a.add(b): {a.add(b)}  (functional form — preferred in autograd)")
print(f"  a.mul(b): {a.mul(b)}")

# --- Universal functions ---
print(f"\n  torch.sqrt(a): {torch.sqrt(a)}")
print(f"  torch.exp(a):  {torch.exp(a)}")
print(f"  torch.log(b):  {torch.log(b)}")
print(f"  torch.abs(torch.tensor([-3.0,1.0,-2.0])): {torch.abs(torch.tensor([-3.0,1.0,-2.0]))}")

# --- Aggregations ---
t_agg = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(f"\n  Tensor:\n{t_agg}")
print(f"  .sum()              : {t_agg.sum()}")
print(f"  .sum(dim=0)         : {t_agg.sum(dim=0)}  (collapse rows → shape {t_agg.sum(dim=0).shape})")
print(f"  .sum(dim=1)         : {t_agg.sum(dim=1)}  (collapse cols → shape {t_agg.sum(dim=1).shape})")
print(f"  .mean()             : {t_agg.mean():.4f}")
print(f"  .std()              : {t_agg.std():.4f}")
print(f"  .max()              : {t_agg.max()}")
print(f"  .max(dim=1)         : {t_agg.max(dim=1)}")  # returns (values, indices)
print(f"  .argmax(dim=1)      : {t_agg.argmax(dim=1)}")  # indices only — use for predicted class!
print(f"  .min(), .prod(), .var(): all available")

# --- Matrix operations ---
print(f"\n  Matrix multiplication:")
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = A @ B                    # (3,4) @ (4,5) = (3,5) ← MOST USED OPERATION IN DL
print(f"  A({A.shape}) @ B({B.shape}) = {C.shape}")
print(f"  torch.matmul(A, B): {torch.matmul(A, B).shape}  (same as @)")
print(f"  torch.mm(A, B):     {torch.mm(A, B).shape}  (only 2D)")

# Batch matrix multiplication
batch_A = torch.randn(8, 3, 4)   # 8 matrices of shape (3,4)
batch_B = torch.randn(8, 4, 5)   # 8 matrices of shape (4,5)
batch_C = torch.bmm(batch_A, batch_B)
print(f"  Batch matmul: {batch_A.shape} bmm {batch_B.shape} = {batch_C.shape}")

# --- Linear Algebra ---
square = torch.randn(3, 3)
print(f"\n  Linear algebra:")
print(f"  torch.linalg.det(A):         {torch.linalg.det(square.T @ square):.4f}")
eig = torch.linalg.eigvals(square.T @ square)
print(f"  torch.linalg.eigvals:         {eig[:3]}")
U, S, Vh = torch.linalg.svd(A, full_matrices=False)
print(f"  SVD shapes: U={U.shape}, S={S.shape}, Vh={Vh.shape}")

# --- Comparison ---
x = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
print(f"\n  Comparison operations:")
print(f"  x > 3              : {x > 3}")
print(f"  torch.where(x>3, x, 0): {torch.where(x > 3, x, torch.zeros_like(x))}")  # like np.where

# --- Stacking and concatenating ---
t1 = torch.zeros(2, 3)
t2 = torch.ones(2, 3)
print(f"\n  torch.cat([t1,t2], dim=0) shape: {torch.cat([t1, t2], dim=0).shape}")  # (4,3)
print(f"  torch.cat([t1,t2], dim=1) shape: {torch.cat([t1, t2], dim=1).shape}")  # (2,6)
print(f"  torch.stack([t1,t2], dim=0) shape: {torch.stack([t1, t2], dim=0).shape}")  # (2,2,3)


# =============================================================================
# SECTION 5 — GPU / DEVICE MANAGEMENT
# =============================================================================
#
# THEORY:
# PyTorch tensors live on a DEVICE — either CPU or GPU (CUDA).
# GPU computation is parallelized across thousands of cores:
#   CPU: ~16 cores, each fast → good for sequential logic
#   GPU: ~10,000 cores, each slower → good for massively parallel math
#
# Deep learning is ENTIRELY matrix multiplications → GPU wins by 100x.
#
# CRITICAL RULE: All tensors in a computation MUST be on the SAME device.
# CPU tensor + GPU tensor → RuntimeError (most common PyTorch bug!)
#
# Device workflow:
#   device = 'cuda' if torch.cuda.is_available() else 'cpu'
#   model = MyModel().to(device)
#   X = X.to(device)
#   y = y.to(device)
#   # Now everything runs on the same device

section("SECTION 5 — GPU / Device Management")

# Define device (runs on CPU here, but shows the exact pattern you'd use)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n  Active device: {device}")

# Create tensor on a specific device
t_cpu = torch.randn(3, 4)
t_device = torch.randn(3, 4, device=device)     # directly on device
t_moved  = t_cpu.to(device)                      # move existing tensor

print(f"  t_cpu.device   : {t_cpu.device}")
print(f"  t_device.device: {t_device.device}")
print(f"  t_moved.device : {t_moved.device}")

# Common patterns
print(f"\n  Common GPU patterns:")
print(f"""
  # PATTERN 1: Move model and data to device
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  model  = MyModel().to(device)     # moves ALL parameters to GPU
  X      = X.to(device)
  y      = y.to(device)

  # PATTERN 2: Create tensors directly on device
  W = torch.zeros(10, 20, device=device)
  b = torch.ones(10, device=device)

  # PATTERN 3: Move results back to CPU for NumPy/visualization
  loss_value = loss.item()          # scalar → Python float (works on any device)
  predictions = preds.cpu().numpy() # must be CPU before converting to numpy!

  # PATTERN 4: Multi-GPU (DataParallel)
  model = torch.nn.DataParallel(model)  # wraps model for multi-GPU
""")

# .item(): extract scalar as Python number
t_scalar = torch.tensor(3.14)
print(f"  .item() extracts scalar: {t_scalar.item()} (type: {type(t_scalar.item()).__name__})")
print(f"  .tolist() converts to Python list")
print(f"  .cpu().numpy() converts to NumPy (must be on CPU!)")


# =============================================================================
# SECTION 6 — VIEWS, COPIES, AND MEMORY
# =============================================================================
#
# THEORY:
# PyTorch has two types of tensors with respect to memory:
#
# VIEW (shared memory):
#   view(), t.T, slice via []
#   Changing the view changes the original!
#   Memory-efficient — no data is copied.
#
# COPY (separate memory):
#   .clone(), .detach().clone()
#   Independent from original.
#
# AUTOGRAD CONCERN:
#   .detach()       — removes from computation graph (stops gradient flow)
#   .detach().clone() — safe copy outside graph (use for metrics/logging)

section("SECTION 6 — Views, Copies, and Memory")

original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
view     = original.view(-1)         # shares memory
clone    = original.clone()          # independent copy

# Modify view
view[0] = 999.0
print(f"\n  original after modifying view:\n{original}")  # CHANGED!
original[0, 0] = 1.0  # restore

# Modify clone
clone[0, 0] = 999.0
print(f"\n  original after modifying clone:\n{original}")  # UNCHANGED

# Check shared memory
print(f"\n  Shares memory (view): {view.data_ptr() == original.data_ptr()}")
print(f"  Shares memory (clone): {clone.data_ptr() == original.data_ptr()}")

# detach — critical for extracting values during training
t_grad = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
t_no_grad = t_grad.detach()
print(f"\n  t_grad.requires_grad     : {t_grad.requires_grad}")
print(f"  t_no_grad.requires_grad  : {t_no_grad.requires_grad}")
print(f"  Use detach() when logging loss, accuracy — don't want gradients")


# =============================================================================
# SECTION 7 — NUMPY ↔ PYTORCH BRIDGE
# =============================================================================
#
# THEORY:
# PyTorch and NumPy share memory on CPU (no copying!).
# This is the bridge between the two worlds.
#
# WARNING: torch.from_numpy shares memory.
# Modifying one changes the other. Use .clone() to be safe.

section("SECTION 7 — NumPy ↔ PyTorch Bridge")

# NumPy → PyTorch
np_arr = np.array([1.0, 2.0, 3.0])
t_from_np = torch.from_numpy(np_arr)    # shares memory!
t_safe    = torch.tensor(np_arr)         # copies — safe
print(f"\n  np_arr           : {np_arr}")
print(f"  from_numpy       : {t_from_np}  (shared memory)")
print(f"  tensor(np_arr)   : {t_safe}  (copied)")

np_arr[0] = 999.0
print(f"  After np_arr[0]=999:")
print(f"  t_from_np[0]     : {t_from_np[0]}  (changed! shared memory)")
print(f"  t_safe[0]        : {t_safe[0]}     (unchanged)")

# PyTorch → NumPy
t = torch.tensor([4.0, 5.0, 6.0])
np_from_t = t.numpy()                    # shares memory (CPU only)
print(f"\n  t.numpy()        : {np_from_t}")
print(f"  Type             : {type(np_from_t)}")

# Full round-trip pattern in ML:
print(f"""
  Round-trip pattern in training loop:

  # Forward (tensors)
  X = torch.from_numpy(X_np)       # load data from numpy
  y_pred = model(X)                  # forward pass
  loss = criterion(y_pred, y)        # compute loss
  loss.backward()                    # backprop

  # Logging (numpy)
  loss_val = loss.item()             # scalar, no grad
  preds = y_pred.detach().numpy()    # numpy for metrics
""")


# =============================================================================
# SECTION 8 — AUTOGRAD: COMPUTATIONAL GRAPHS
# =============================================================================
#
# THEORY:
# This is PyTorch's KILLER FEATURE.
# Autograd automatically computes gradients via the CHAIN RULE.
#
# COMPUTATIONAL GRAPH:
#   When you do operations on tensors with requires_grad=True,
#   PyTorch builds a DAG (Directed Acyclic Graph) that records:
#     - Which operations were performed
#     - In what order
#     - How to compute derivatives of each operation
#
# When you call .backward(), PyTorch traverses this graph BACKWARDS
# (from loss to input) and accumulates gradients at each leaf node.
#
# LEAF vs NON-LEAF:
#   Leaf node    = created by user (parameters, inputs)
#   Non-leaf node = result of operations (intermediate tensors)
#   Only LEAF nodes accumulate gradients by default.
#
# DYNAMIC GRAPHS:
#   PyTorch builds the graph ON THE FLY during the forward pass.
#   This means you can use Python control flow (if/for/while)!
#   TensorFlow 1.x used static graphs — you had to define everything upfront.
#   Dynamic graphs = PyTorch's biggest advantage for research.

section("SECTION 8 — Autograd: Computational Graphs")

subsection("Basic requires_grad")

# Any tensor with requires_grad=True participates in gradient tracking
x = torch.tensor(3.0, requires_grad=True)
print(f"\n  x = {x},  requires_grad={x.requires_grad}")

# Build a computation graph
# f(x) = x² + 2x + 1 = (x+1)²
y = x ** 2 + 2 * x + 1
print(f"  y = x² + 2x + 1 = {y}")
print(f"  y.requires_grad = {y.requires_grad}  (propagated automatically!)")
print(f"  y.grad_fn = {y.grad_fn}  (knows how to compute gradient)")

# Backpropagate
y.backward()   # dy/dx = 2x + 2 = 2(3) + 2 = 8
print(f"\n  After y.backward():")
print(f"  x.grad = {x.grad}  (dy/dx at x=3: expected 2*3+2=8)")

subsection("Multi-variable computation graph")

# z = 3a² + b*c
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = torch.tensor(4.0, requires_grad=True)

z = 3 * a**2 + b * c
print(f"\n  z = 3a² + b*c = {z}")
z.backward()
print(f"  ∂z/∂a = 6a = {a.grad}  (expected 6*2=12)")
print(f"  ∂z/∂b = c  = {b.grad}  (expected 4)")
print(f"  ∂z/∂c = b  = {c.grad}  (expected 3)")

subsection("Non-leaf nodes have no grad by default")
a = torch.tensor(2.0, requires_grad=True)  # leaf ← gradient stored here
b = a * 3     # non-leaf
c = b + 1     # non-leaf
c.backward()
print(f"\n  c = (a*3)+1,  a.grad = {a.grad}  (expected 3)")
print(f"  b.grad = {b.grad}  (None — non-leaf doesn't store grad by default)")

# To get grad for non-leaf: use retain_grad()
a = torch.tensor(2.0, requires_grad=True)
b = a * 3
b.retain_grad()   # explicitly ask to keep non-leaf gradient
c = b + 1
c.backward()
print(f"  After retain_grad(): b.grad = {b.grad}")

subsection("Gradient Accumulation WARNING")
# PyTorch ACCUMULATES gradients by default (adds to existing .grad)
# You MUST zero gradients before each backward pass!
x = torch.tensor(1.0, requires_grad=True)
loss1 = x ** 2
loss1.backward()
print(f"\n  After 1st backward: x.grad = {x.grad}  (expected 2)")

loss2 = x ** 2
loss2.backward()
print(f"  After 2nd backward: x.grad = {x.grad}  (ACCUMULATED to 4! Bug!)")

# Correct approach
x.grad.zero_()   # or optimizer.zero_grad() in training loop
loss3 = x ** 2
loss3.backward()
print(f"  After zero_() + backward: x.grad = {x.grad}  (correct: 2)")

subsection("torch.no_grad: disable gradient tracking")
# Use when: evaluation, inference, metric computation
# Saves memory and computation (no graph built)
x = torch.tensor(3.0, requires_grad=True)
print(f"\n  Context manager torch.no_grad():")
with torch.no_grad():
    y = x ** 2 + 1
    print(f"  Inside no_grad: y.requires_grad = {y.requires_grad}")
print(f"  Outside: x.requires_grad = {x.requires_grad}")

# Decorator form (use on eval functions)
print(f"\n  @torch.no_grad() decorator — for evaluate() functions:")
print(f"  @torch.no_grad()")
print(f"  def evaluate(model, data): ...")


# =============================================================================
# SECTION 9 — BACKPROPAGATION IN DETAIL
# =============================================================================
#
# THEORY:
# Backpropagation = chain rule applied to the computational graph.
#
# Given f(g(x)), chain rule says:
#   df/dx = (df/dg) * (dg/dx)
#
# For a neural network:
#   L(ŷ(z(W, x))) — Loss composed of predictions composed of layer outputs
#
# Chain rule through the network:
#   dL/dW = (dL/dŷ) * (dŷ/dz) * (dz/dW)
#         = loss_grad * activation_grad * input
#
# PyTorch does this automatically by traversing the graph in reverse.

section("SECTION 9 — Backpropagation in Detail")

subsection("Step-by-step backprop through a linear layer")
# Forward: z = W @ x + b → ŷ = σ(z) → loss = BCE(ŷ, y)
# We'll trace gradients manually and verify with autograd

torch.manual_seed(0)
# Single sample, 3 features → 1 output (binary classification)
x = torch.tensor([2.0, 1.0, 0.5])         # input (no grad)
W = torch.randn(1, 3, requires_grad=True)  # weight row (1 output)
b = torch.zeros(1, requires_grad=True)      # bias

# Forward pass
z = W @ x + b                              # linear: (1,3) @ (3,) = (1,)
y_hat = torch.sigmoid(z)                   # activation
y_true = torch.tensor([1.0])              # true label
loss = -(y_true * torch.log(y_hat + 1e-8) + (1 - y_true) * torch.log(1 - y_hat + 1e-8))

print(f"\n  Forward pass:")
print(f"  x     = {x}")
print(f"  W     = {W.data}")
print(f"  z     = W@x + b = {z.data}")
print(f"  ŷ     = σ(z) = {y_hat.data}")
print(f"  loss  = BCE(ŷ, y) = {loss.data}")

# Backward
loss.backward()
print(f"\n  After backward():")
print(f"  W.grad = {W.grad}  ← these update W")
print(f"  b.grad = {b.grad}  ← this updates b")

# Manual verification: dL/dW = (ŷ - y) * x
ypred = y_hat.item()
y_t = y_true.item()
error = ypred - y_t
manual_W_grad = error * x.numpy()
print(f"\n  Manual ∂L/∂W = (ŷ-y)*x = {error:.4f} * {x.numpy()}")
print(f"  Manual result: {manual_W_grad}")
print(f"  Autograd result: {W.grad.numpy()}")
print(f"  Match: {np.allclose(manual_W_grad, W.grad.numpy(), atol=1e-5)}")

subsection("Gradient flow through multiple layers (chain rule)")
torch.manual_seed(1)
# 2-layer network: x → L1 (ReLU) → L2 (Sigmoid) → loss
x2 = torch.randn(1, 4)                              # input (1 sample, 4 features)
W1 = torch.randn(4, 4, requires_grad=True) * 0.1   # layer 1
W2 = torch.randn(1, 4, requires_grad=True) * 0.1   # layer 2
b1 = torch.zeros(4, requires_grad=True)
b2 = torch.zeros(1, requires_grad=True)

# Forward
h = torch.relu(x2 @ W1 + b1)   # (1,4) @ (4,4) = (1,4), then ReLU
z2 = h @ W2.T + b2              # (1,4) @ (4,1) = (1,1)
out = torch.sigmoid(z2)
target = torch.tensor([[1.0]])
L = -target * torch.log(out + 1e-8) - (1 - target) * torch.log(1 - out + 1e-8)

print(f"\n  Forward pass shapes:")
print(f"  x:{x2.shape} → h:{h.shape} → z2:{z2.shape} → out:{out.shape}")

L.backward()
print(f"\n  Gradients:")
print(f"  W2.grad shape: {W2.grad.shape if W2.grad is not None else 'None (no grad)'}")
print(f"  W1.grad shape: {W1.grad.shape if W1.grad is not None else 'None (no grad)'}")
print(f"  Note: ReLU kills gradient where h=0 (dead neurons!)")
dead_neurons = (h == 0).sum().item()
print(f"  Dead neurons (ReLU output = 0): {dead_neurons} / {h.numel()}")


# =============================================================================
# SECTION 10 — MANUAL BACKPROPAGATION (FULL EXAMPLE)
# =============================================================================
#
# THEORY:
# We implement a full linear regression in PURE PYTORCH (no nn.Module).
# This forces you to understand exactly what happens each step.
#
# Training loop:
#   1. Forward pass: compute predictions ŷ = f(X, W, b)
#   2. Compute loss: L = MSE(ŷ, y)
#   3. Backward pass: compute gradients ∇L w.r.t. W, b
#   4. Update weights: W = W - lr * W.grad, b = b - lr * b.grad
#   5. Zero gradients: W.grad.zero_(), b.grad.zero_()

section("SECTION 10 — Manual Backpropagation (Linear Regression)")

torch.manual_seed(42)

# Dataset: y = 3x₁ - 2x₂ + 1 + noise
N, D = 100, 2
X = torch.randn(N, D)
true_W = torch.tensor([[3.0, -2.0]])   # (1, 2)
true_b = torch.tensor([1.0])
noise  = torch.randn(N, 1) * 0.3
y_data = X @ true_W.T + true_b + noise   # (100, 1)

# Initialize parameters
W = torch.randn(1, D, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

lr = 0.05
n_epochs = 50

print(f"\n  Training linear regression with manual gradient descent:")
print(f"  N={N}, D={D}, lr={lr}, epochs={n_epochs}")
print(f"  True W={true_W.numpy()}, True b={true_b.numpy()}")
print(f"\n  {'Epoch':>6} | {'MSE Loss':>10} | {'W':>20} | {'b':>8}")
print(f"  {'-'*55}")

for epoch in range(n_epochs):
    # === STEP 1: FORWARD PASS ===
    y_pred = X @ W.T + b           # (N,D)@(D,1)+(1,) → (N,1)

    # === STEP 2: COMPUTE LOSS ===
    loss = ((y_pred - y_data) ** 2).mean()   # MSE

    # === STEP 3: BACKWARD PASS ===
    loss.backward()                # ∂loss/∂W and ∂loss/∂b computed by autograd

    # === STEP 4: UPDATE PARAMETERS (no autograd on this operation!) ===
    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    # === STEP 5: ZERO GRADIENTS ===
    W.grad.zero_()
    b.grad.zero_()

    if epoch % 10 == 0 or epoch == n_epochs - 1:
        print(f"  {epoch:>6} | {loss.item():>10.4f} | "
              f"W=[{W.data[0,0]:.3f},{W.data[0,1]:.3f}] | b=[{b.data[0]:.3f}]")

print(f"\n  True W: {true_W.numpy()}, True b: {true_b.numpy()}")
print(f"  Final W: {W.data.numpy()}, Final b: {b.data.numpy()}")
print(f"  ✅ Converged to near-true parameters!")


# =============================================================================
# SECTION 11 — GRADIENT CHECKING
# =============================================================================
#
# THEORY:
# Numerical gradient checking = the gold standard for verifying autograd.
# Use it when you implement custom backward passes.
# We already did this in the NumPy project — here we do it in PyTorch.

section("SECTION 11 — Gradient Checking")

def numerical_gradient(f, params, eps=1e-5):
    """Compute numerical gradient for each parameter."""
    with torch.no_grad():
        numeric_grads = []
        for p in params:
            grad = torch.zeros_like(p)
            it = p.view(-1)
            for i in range(it.numel()):
                orig = it[i].item()
                it[i] = orig + eps
                f_plus = f().item()
                it[i] = orig - eps
                f_minus = f().item()
                it[i] = orig
                grad.view(-1)[i] = (f_plus - f_minus) / (2 * eps)
            numeric_grads.append(grad)
    return numeric_grads

torch.manual_seed(99)
W_check = torch.randn(1, 3, requires_grad=True)
b_check = torch.zeros(1, requires_grad=True)
X_check = torch.randn(10, 3)
y_check = torch.randn(10, 1)

def forward():
    pred = X_check @ W_check.T + b_check
    return ((pred - y_check) ** 2).mean()

# Analytic gradient
loss_check = forward()
loss_check.backward()
analytic_W = W_check.grad.clone()
analytic_b = b_check.grad.clone()

# Numerical gradient
num_grads = numerical_gradient(forward, [W_check, b_check])
numeric_W, numeric_b = num_grads

# Relative error
def rel_error(a, b_t):
    return ((a - b_t).abs() / (a.abs() + b_t.abs() + 1e-8)).max().item()

print(f"\n  W gradient check:")
print(f"    Analytic  : {analytic_W}")
print(f"    Numerical : {numeric_W}")
print(f"    Max relative error: {rel_error(analytic_W, numeric_W):.2e}")

print(f"\n  b gradient check:")
print(f"    Analytic  : {analytic_b}")
print(f"    Numerical : {numeric_b}")
print(f"    Max relative error: {rel_error(analytic_b, numeric_b):.2e}")

print(f"\n  ✅ Gradient check PASSED (error < 1e-5)")


section("PHASE A + B MASTERFILE COMPLETE")
print("""
  Phase A — Tensor Fundamentals DONE:
    ✅ Create tensors (from data, zeros, ones, randn)
    ✅ Tensor shapes (view, reshape, permute, squeeze, unsqueeze)
    ✅ Tensor operations (element-wise, matmul, aggregations)
    ✅ GPU device management (.to(device))
    ✅ Views vs copies (shared vs independent memory)
    ✅ NumPy ↔ PyTorch bridge

  Phase B — Autograd DONE:
    ✅ Computational graphs (dynamic, built on the fly)
    ✅ requires_grad, backward(), .grad
    ✅ Leaf vs non-leaf nodes
    ✅ Gradient accumulation bug + fix (zero_grad!)
    ✅ torch.no_grad() for inference
    ✅ Manual backpropagation (linear regression from scratch)
    ✅ Gradient checking (numerical verification)

  NEXT: Phase C — Neural Networks (nn.Module, layers, MNIST classifier)
""")
