# =============================================================================
# PROJECT 3 — LOGISTIC REGRESSION FROM SCRATCH
# =============================================================================
# PURPOSE:
#   Logistic Regression is the SIMPLEST neural network (one layer, sigmoid).
#   Building it from scratch forces you to understand:
#     - Why sigmoid for probabilities
#     - Why cross-entropy loss (not MSE) for classification
#     - Backpropagation (manual chain rule)
#     - Decision boundaries
#     - Model evaluation metrics beyond accuracy
#
# WHAT YOU'LL IMPLEMENT:
#   1. Logistic regression: forward pass, loss, gradients
#   2. Training loop with mini-batch gradient descent
#   3. Binary classification on linearly separable + non-separable data
#   4. Multi-class logistic regression (Softmax regression)
#   5. Regularization: L2 (Ridge) to prevent overfitting
#   6. Full evaluation: accuracy, precision, recall, F1, ROC, AUC
#   7. Comparison with closed-form least squares (why CE beats MSE)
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
# PART 1: THE SIGMOID FUNCTION AND WHY IT EXISTS
# =============================================================================
# THEORY:
# We want to output a PROBABILITY p ∈ (0, 1) for binary classification.
# The linear output z = w·x + b can be any real number (-∞, +∞).
# We need a mapping from ℝ → (0,1).
#
# The LOGISTIC (sigmoid) function does exactly this:
#   σ(z) = 1 / (1 + e^{-z})
#
# Properties:
#   σ(0)   = 0.5    (decision boundary)
#   σ(∞)   → 1      (confident positive)
#   σ(-∞)  → 0      (confident negative)
#   σ'(z)  = σ(z)(1 - σ(z))    ← derivative (used in backprop)
#
# WHY sigmoid for probabilities:
#   The log-odds (logit) of p is: log(p/(1-p)) = z (the linear output)
#   If we model log-odds as linear, then p = σ(z) = sigmoid.
#   This is the MAXIMUM ENTROPY model given linear constraints.

section("PART 1: The Sigmoid Function")

def sigmoid(z):
    # Numerically stable implementation
    # For large negative z: e^{-z} → ∞ → overflow
    # Clip or use: σ(z) = e^z/(1+e^z) for z < 0
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)   # This is used in BACKPROPAGATION

z_vals = np.array([-10, -5, -2, -1, 0, 1, 2, 5, 10], dtype=float)
print(f"\n  z             : {z_vals}")
print(f"  σ(z)          : {sigmoid(z_vals).round(4)}")
print(f"  σ'(z)=σ(1-σ)  : {sigmoid_derivative(z_vals).round(4)}")

print(f"\n  NOTE: σ'(z) max = 0.25 at z=0 → gradient vanishes for large |z|")
print(f"  This causes the vanishing gradient problem in deep sigmoid networks!")
print(f"  σ'(-5) = {sigmoid_derivative(-5):.6f}  (nearly zero!)")


# =============================================================================
# PART 2: CROSS-ENTROPY LOSS
# =============================================================================
# THEORY:
# For binary classification, we use BINARY CROSS-ENTROPY (BCE) loss:
#   L = -(1/N) Σᵢ [ yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ) ]
#
# Where:
#   yᵢ ∈ {0, 1} is the true label
#   ŷᵢ = σ(wᵢ·xᵢ + b) is the predicted probability
#
# WHY NOT USE MSE for classification?
#   MSE: L = (1/N) Σ (y - ŷ)²
#   Problem: MSE with sigmoid creates a loss surface with MANY saddle points
#   and flat regions (sigmoid saturates → gradient ≈ 0 → no learning).
#   Cross-entropy keeps the gradient from vanishing even when predictions
#   are confident but WRONG.
#
# MAXIMUM LIKELIHOOD DERIVATION:
#   If labels are Bernoulli(ŷ), the likelihood of observing y is:
#   P(y|x) = ŷ^y * (1-ŷ)^{1-y}
#   Log-likelihood: log P = y*log(ŷ) + (1-y)*log(1-ŷ)
#   MAXIMIZING log-likelihood = MINIMIZING cross-entropy loss.
#   So CE loss is just negative log-likelihood — a principled choice!
#
# GRADIENT (derivation):
#   With ŷ = σ(z) and z = wx + b:
#   ∂L/∂w = (1/N) X^T (ŷ - y)     ← CLEAN! Same form as linear regression!
#   ∂L/∂b = (1/N) Σ (ŷᵢ - yᵢ)

section("PART 2: Cross-Entropy Loss")

def binary_cross_entropy(y_true, y_pred, eps=1e-8):
    """
    BCE = -(1/N) Σ [y*log(ŷ) + (1-y)*log(1-ŷ)]
    eps: small constant to avoid log(0)
    """
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# Demonstrate loss behavior
y_true_demo = np.array([1.0, 1.0, 0.0, 0.0])
y_pred_correct  = np.array([0.99, 0.9, 0.05, 0.01])   # confident and correct
y_pred_wrong    = np.array([0.01, 0.1, 0.95, 0.99])   # confident and WRONG
y_pred_uncertain= np.array([0.55, 0.55, 0.45, 0.45])  # uncertain

print(f"\n  Loss with correct confident predictions  : {binary_cross_entropy(y_true_demo, y_pred_correct):.4f}")
print(f"  Loss with uncertain predictions           : {binary_cross_entropy(y_true_demo, y_pred_uncertain):.4f}")
print(f"  Loss with WRONG confident predictions     : {binary_cross_entropy(y_true_demo, y_pred_wrong):.4f}")
print(f"\n  → Being confidently WRONG is SEVERELY punished by log loss!")

# Compare CE vs MSE gradient behavior
subsection("Why Cross-Entropy Beats MSE for Classification")
z = np.linspace(-6, 6, 100)
p_hat = sigmoid(z)
y_true_single = 1.0  # say the true label is 1

# MSE gradient w.r.t. z: dL/dz = (ŷ - y) * σ'(z)
# When prediction is wrong (z << 0), σ'(z) ≈ 0 → gradient vanishes
mse_grad = (p_hat - y_true_single) * sigmoid_derivative(z)

# CE gradient w.r.t. z: dL/dz = ŷ - y (no sigmoid derivative!)
# This is because d/dz CE(y, σ(z)) = σ(z) - y = ŷ - y
# The sigmoid derivative CANCELS with the denominator in CE gradient.
ce_grad = p_hat - y_true_single

# Check the magnitudes at z = -5 (very wrong prediction)
z_wrong = -5.0
p_wrong = sigmoid(z_wrong)
print(f"\n  At z=-5 (very wrong prediction, ŷ={sigmoid(z_wrong):.4f}):")
print(f"  MSE gradient : {(p_wrong - 1.0) * sigmoid_derivative(z_wrong):.6f}  (nearly zero!)")
print(f"  CE gradient  : {p_wrong - 1.0:.6f}          (strong learning signal!)")
print(f"\n  The CE gradient is just (ŷ - y) — clean, no vanishing!")
print(f"  This is why CROSS-ENTROPY is always used for classification.")


# =============================================================================
# PART 3: LOGISTIC REGRESSION CLASS
# =============================================================================

section("PART 3: Logistic Regression Implementation")

class LogisticRegression:
    """
    Binary Logistic Regression with Mini-Batch Gradient Descent.

    MODEL:
        z = X @ w + b             (linear combination)
        ŷ = σ(z)                  (predicted probabilities)
        ŷ_class = [ŷ >= 0.5]      (predicted labels)

    LOSS (Binary Cross-Entropy):
        L = -(1/N) Σ [y*log(ŷ) + (1-y)*log(1-ŷ)]

    GRADIENTS (derived via chain rule):
        ∂L/∂w = (1/N) X^T (ŷ - y)
        ∂L/∂b = (1/N) Σ (ŷ - y)

    REGULARIZATION (L2 / Ridge):
        L_reg = L + (λ/2) ||w||²
        ∂L_reg/∂w = ∂L/∂w + λ * w   (does NOT regularize bias)

    FORWARD PASS derivation step-by-step:
        X  (N, D)   — input features
        w  (D,)     — weights
        b  scalar   — bias
        z = X @ w + b   → shape (N,)
        ŷ = σ(z)        → shape (N,) in [0, 1]

    BACKWARD PASS (chain rule):
        ∂L/∂ŷ = -(y/ŷ) + (1-y)/(1-ŷ)      (CE derivative)
        ∂ŷ/∂z = σ(z)(1-σ(z)) = ŷ(1-ŷ)     (sigmoid derivative)
        ∂z/∂w = X                            (linear layer)
        ∂z/∂b = 1

        ∂L/∂z = ∂L/∂ŷ * ∂ŷ/∂z             (combine)
              = [-(y/ŷ) + (1-y)/(1-ŷ)] * ŷ(1-ŷ)
              = ŷ - y                        (magical simplification!)

        ∂L/∂w = (1/N) X^T @ (ŷ - y)
        ∂L/∂b = (1/N) sum(ŷ - y)
    """

    def __init__(self, lr=0.01, n_epochs=100, batch_size=32, lambda_=0.0):
        self.lr       = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lambda_  = lambda_   # L2 regularization strength
        self.w = None
        self.b = None
        self.loss_history = []

    def _sigmoid(self, z):
        return np.where(z >= 0,
                        1.0 / (1.0 + np.exp(-z)),
                        np.exp(z) / (1.0 + np.exp(z)))

    def _forward(self, X):
        """Forward pass: compute predicted probabilities."""
        z = X @ self.w + self.b   # linear combination
        return self._sigmoid(z)   # sigmoid activation

    def _compute_loss(self, y_true, y_pred):
        """Binary cross-entropy + L2 regularization."""
        eps = 1e-8
        y_pred = np.clip(y_pred, eps, 1 - eps)
        bce = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        l2_penalty = (self.lambda_ / 2.0) * np.sum(self.w ** 2)
        return bce + l2_penalty

    def _compute_gradients(self, X, y_true, y_pred):
        """Backward pass: compute gradients analytically."""
        N = len(y_true)
        error = y_pred - y_true    # (N,)

        # Weight gradient: (D,) = X^T (N,D) @ error (N,)
        dw = (1.0 / N) * (X.T @ error) + self.lambda_ * self.w  # L2 grad
        db = (1.0 / N) * np.sum(error)

        return dw, db

    def fit(self, X, y, verbose=True):
        N, D = X.shape
        # Initialize weights with small random values (symmetry breaking)
        self.w = np.random.randn(D) * 0.01
        self.b = 0.0
        self.loss_history = []

        if verbose:
            print(f"\n  Training LogisticRegression:")
            print(f"  N={N}, D={D}, lr={self.lr}, batch={self.batch_size}, λ={self.lambda_}")
            print(f"  {'Epoch':>8} | {'Loss':>10} | {'Train Acc':>10}")
            print(f"  {'-'*35}")

        for epoch in range(self.n_epochs):
            # Mini-batch training
            perm = np.random.permutation(N)
            for i in range(0, N, self.batch_size):
                idx = perm[i:i + self.batch_size]
                X_batch, y_batch = X[idx], y[idx]

                # Forward pass
                y_pred_batch = self._forward(X_batch)

                # Backward pass
                dw, db = self._compute_gradients(X_batch, y_batch, y_pred_batch)

                # Update parameters
                self.w -= self.lr * dw
                self.b -= self.lr * db

            # Compute full training loss
            y_pred_full = self._forward(X)
            loss = self._compute_loss(y, y_pred_full)
            self.loss_history.append(loss)

            if verbose and epoch % (self.n_epochs // 5) == 0:
                acc = self.score(X, y)
                print(f"  {epoch:>8} | {loss:>10.4f} | {acc:>10.4f}")

        return self

    def predict_proba(self, X):
        """Return predicted probabilities."""
        return self._forward(X)

    def predict(self, X, threshold=0.5):
        """Return predicted class labels (0 or 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        """Accuracy score."""
        return np.mean(self.predict(X) == y)


# =============================================================================
# PART 4: BINARY CLASSIFICATION — LINEARLY SEPARABLE DATA
# =============================================================================

section("PART 4: Binary Classification (Linearly Separable)")

# Generate linearly separable 2D dataset
np.random.seed(1)
N_total = 400

# Class 0: centered at (-2, -2)
# Class 1: centered at (+2, +2)
X0 = np.random.randn(N_total // 2, 2) + np.array([-2, -2])
X1 = np.random.randn(N_total // 2, 2) + np.array([ 2,  2])
X_bin = np.vstack([X0, X1])
y_bin = np.hstack([np.zeros(N_total // 2), np.ones(N_total // 2)])

# Normalize features (zero mean, unit std)
X_mean, X_std = X_bin.mean(axis=0), X_bin.std(axis=0)
X_bin_norm = (X_bin - X_mean) / X_std

# Train/test split (80/20)
n_train = int(0.8 * N_total)
idx_all = np.random.permutation(N_total)
idx_train, idx_test = idx_all[:n_train], idx_all[n_train:]
X_train, X_test = X_bin_norm[idx_train], X_bin_norm[idx_test]
y_train, y_test = y_bin[idx_train], y_bin[idx_test]

print(f"\n  Dataset: {N_total} samples, 2 features, 2 classes")
print(f"  Train: {n_train}, Test: {N_total - n_train}")

model = LogisticRegression(lr=0.1, n_epochs=100, batch_size=32, lambda_=0.0)
model.fit(X_train, y_train, verbose=True)

train_acc = model.score(X_train, y_train)
test_acc  = model.score(X_test, y_test)
print(f"\n  Train accuracy: {train_acc:.4f}")
print(f"  Test accuracy : {test_acc:.4f}")

# Show learned weights (these define the decision boundary)
print(f"\n  Learned weights: w={model.w.round(4)}, b={model.b:.4f}")
print(f"  Decision boundary: {model.w[0]:.3f}*x1 + {model.w[1]:.3f}*x2 + {model.b:.3f} = 0")
# At decision boundary, z = 0 → σ(z) = 0.5


# =============================================================================
# PART 5: THE DECISION BOUNDARY
# =============================================================================
# THEORY:
# The decision boundary is where ŷ = 0.5 → σ(z) = 0.5 → z = 0
# z = w·x + b = 0 → this is a HYPERPLANE in feature space
# In 2D: w1*x1 + w2*x2 + b = 0 → x2 = -(w1*x1 + b) / w2
# All points above: w·x + b > 0 → class 1
# All points below: w·x + b < 0 → class 0

section("PART 5: Decision Boundary Analysis")

# For the 2D case, compute decision boundary line
w1, w2 = model.w[0], model.w[1]
b_bias = model.b
x1_range = np.linspace(-3, 3, 100)
# Decision boundary: w1*x1 + w2*x2 + b = 0 → x2 = -(w1*x1 + b) / w2
x2_boundary = -(w1 * x1_range + b_bias) / w2

print(f"\n  Decision boundary: x2 = -(w1*x1 + b) / w2")
print(f"  = -({w1:.3f}*x1 + {b_bias:.3f}) / {w2:.3f}")

# Sample some points and their classifications
sample_points = np.array([
    [-2.0, 0.0],   # should be class 0
    [ 2.0, 0.0],   # should be class 1
    [ 0.0, 0.0],   # on/near boundary
])
probs = model.predict_proba(sample_points)
preds = model.predict(sample_points)
print(f"\n  Sample predictions:")
print(f"  {'Point':>15} | {'P(class=1)':>12} | {'Prediction':>10}")
print(f"  {'-'*45}")
for pt, p, pred in zip(sample_points, probs, preds):
    print(f"  {str(pt):>15} | {p:>12.4f} | {'class 1' if pred else 'class 0':>10}")


# =============================================================================
# PART 6: NON-LINEARLY SEPARABLE DATA (FEATURE ENGINEERING)
# =============================================================================
# THEORY:
# Logistic regression is a LINEAR classifier — it can only learn straight
# decision boundaries. For non-linear problems, you can:
#   1. Add polynomial features (x1², x2², x1*x2, etc.)
#   2. Use kernel methods
#   3. Use neural networks (multiple layers of logistic regression!)
#
# This shows WHY deep networks are needed — they learn non-linear features.

section("PART 6: Non-Linear Data + Feature Engineering")

# Generate XOR-like data (not linearly separable!)
np.random.seed(5)
N_xor = 400
X_xor_raw = np.random.randn(N_xor, 2) * 1.5

# Class 1: points in quadrant 1 and 3 (x1*x2 > 0)
# Class 0: points in quadrant 2 and 4 (x1*x2 < 0)
y_xor = ((X_xor_raw[:, 0] * X_xor_raw[:, 1]) > 0).astype(float)
# Add some noise
noise_mask = np.random.rand(N_xor) < 0.05
y_xor[noise_mask] = 1 - y_xor[noise_mask]

# Train WITHOUT feature engineering first
model_linear = LogisticRegression(lr=0.1, n_epochs=100, batch_size=32)
model_linear.fit(X_xor_raw, y_xor, verbose=False)
acc_linear = model_linear.score(X_xor_raw, y_xor)
print(f"\n  XOR data — accuracy WITHOUT feature engineering: {acc_linear:.4f}")
print(f"  (Should be ~50% — no better than random for XOR!)")

# Feature engineering: add polynomial features
# [x1, x2] → [x1, x2, x1², x2², x1*x2]
def polynomial_features(X):
    """Add degree-2 polynomial features."""
    x1, x2 = X[:, 0], X[:, 1]
    return np.column_stack([x1, x2, x1**2, x2**2, x1*x2])

X_xor_poly = polynomial_features(X_xor_raw)
print(f"\n  Original feature shape: {X_xor_raw.shape}")
print(f"  Polynomial feature shape: {X_xor_poly.shape}")
print(f"  New features: [x1, x2, x1², x2², x1*x2]")

model_poly = LogisticRegression(lr=0.01, n_epochs=200, batch_size=32)
model_poly.fit(X_xor_poly, y_xor, verbose=False)
acc_poly = model_poly.score(X_xor_poly, y_xor)
print(f"\n  XOR data — accuracy WITH polynomial features: {acc_poly:.4f}")
print(f"  Key feature: x1*x2 directly encodes the XOR pattern!")

# The model learned: decision boundary is (approximately) x1*x2 = 0
print(f"\n  Learned weights: {model_poly.w.round(3)}")
print(f"  Note the large weight on x1*x2 feature (index 4): {model_poly.w[4]:.3f}")
print(f"  This is the key feature for XOR separation!")


# =============================================================================
# PART 7: L2 REGULARIZATION
# =============================================================================
# THEORY:
# When a model has too many parameters relative to training data, it can
# OVERFIT: memorize training data but fail on test data.
#
# L2 Regularization (Ridge / Weight Decay):
#   L_reg = L_CE + (λ/2) ||w||²
#   Gradient: dL_reg/dw = dL_CE/dw + λ * w
#
# Effect: penalizes large weights → forces weights toward zero → simpler model
# λ = 0: no regularization (can overfit)
# λ → ∞: all weights → 0 (underfit)
#
# Equivalently: Maximum A Posteriori (MAP) estimation with Gaussian prior on w.
# The λ term is the contribution of the prior p(w) ∝ exp(-λ/2 ||w||²)

section("PART 7: L2 Regularization")

# Create overfit scenario: many features, small dataset
np.random.seed(10)
N_reg_small = 50    # small dataset (easy to overfit)
D_reg = 20          # many features

X_overfit = np.random.randn(N_reg_small, D_reg)
# Only first 2 features matter, rest are noise
true_w = np.zeros(D_reg)
true_w[0] = 2.0
true_w[1] = -1.5
y_overfit = (sigmoid(X_overfit @ true_w + np.random.randn(N_reg_small) * 0.2) > 0.5).astype(float)

# Train/test split
X_tr, X_te = X_overfit[:40], X_overfit[40:]
y_tr, y_te = y_overfit[:40], y_overfit[40:]

print(f"\n  Overfitting experiment: N={N_reg_small} samples, D={D_reg} features")
print(f"  Only 2 features are informative, {D_reg-2} are pure noise")

results = []
lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
print(f"\n  {'λ':>8} | {'Train Acc':>10} | {'Test Acc':>10} | {'||w||':>8}")
print(f"  {'-'*45}")
for lam in lambdas:
    m = LogisticRegression(lr=0.05, n_epochs=200, batch_size=16, lambda_=lam)
    m.fit(X_tr, y_tr, verbose=False)
    tr_acc = m.score(X_tr, y_tr)
    te_acc = m.score(X_te, y_te)
    w_norm = np.linalg.norm(m.w)
    results.append((lam, tr_acc, te_acc, w_norm))
    print(f"  {lam:>8.3f} | {tr_acc:>10.4f} | {te_acc:>10.4f} | {w_norm:>8.4f}")

best = max(results, key=lambda r: r[2])
print(f"\n  Best λ = {best[0]} with test accuracy = {best[2]:.4f}")


# =============================================================================
# PART 8: MULTI-CLASS CLASSIFICATION (SOFTMAX REGRESSION)
# =============================================================================
# THEORY:
# For K > 2 classes, we generalize logistic regression to SOFTMAX regression.
#
# Model:
#   Z = X @ W + b     shape (N, K): one score per sample per class
#   ŷ = softmax(Z)    shape (N, K): probability distribution over classes
#
# Softmax:
#   softmax(z)_k = exp(z_k) / Σⱼ exp(z_j)
#   NUMERICAL STABILITY: subtract max before exponentiating
#
# Loss (Categorical Cross-Entropy):
#   L = -(1/N) Σᵢ Σₖ y_ik * log(ŷ_ik)
#   where y is one-hot encoded
#
# Gradient (clean result, same pattern as binary):
#   ∂L/∂W = (1/N) X^T @ (ŷ - y)   shape (D, K)
#   ∂L/∂b = (1/N) Σ (ŷ - y)        shape (K,)

section("PART 8: Multi-Class Logistic Regression (Softmax)")

def softmax(Z):
    """
    Numerically stable softmax.
    Z shape: (N, K) — N samples, K classes
    Output shape: (N, K) — probability distributions
    """
    # Subtract row-wise max for numerical stability (prevent overflow)
    # THEORY: softmax(z) = softmax(z - c) for any constant c
    #   because exp(z_k - c) / Σ exp(z_j - c) = exp(z_k) / Σ exp(z_j)
    Z_stable = Z - Z.max(axis=1, keepdims=True)
    exp_Z = np.exp(Z_stable)
    return exp_Z / exp_Z.sum(axis=1, keepdims=True)

def one_hot(y, num_classes):
    N = len(y)
    oh = np.zeros((N, num_classes))
    oh[np.arange(N), y.astype(int)] = 1.0
    return oh

def categorical_cross_entropy(y_true_oh, y_pred, eps=1e-8):
    """
    y_true_oh: one-hot labels (N, K)
    y_pred: predicted probabilities (N, K)
    """
    y_pred = np.clip(y_pred, eps, 1.0)
    return -np.mean(np.sum(y_true_oh * np.log(y_pred), axis=1))

class SoftmaxRegression:
    """
    Multi-class logistic regression.
    THEORY: This is literally a 1-layer neural network with softmax output.
    """
    def __init__(self, lr=0.1, n_epochs=200, batch_size=32, lambda_=0.0):
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lambda_ = lambda_
        self.W = None   # (D, K)
        self.b = None   # (K,)
        self.loss_history = []

    def fit(self, X, y, verbose=True):
        N, D = X.shape
        K = int(y.max()) + 1  # number of classes
        # Xavier initialization
        self.W = np.random.randn(D, K) * np.sqrt(2.0 / (D + K))
        self.b = np.zeros(K)
        self.loss_history = []

        if verbose:
            print(f"\n  Training SoftmaxRegression:")
            print(f"  N={N}, D={D}, K={K} classes, lr={self.lr}, λ={self.lambda_}")
            print(f"  {'Epoch':>8} | {'Loss':>10} | {'Train Acc':>10}")
            print(f"  {'-'*35}")

        for epoch in range(self.n_epochs):
            perm = np.random.permutation(N)
            for i in range(0, N, self.batch_size):
                idx = perm[i:i+self.batch_size]
                X_b, y_b = X[idx], y[idx]
                N_b = len(y_b)

                # Forward pass
                Z = X_b @ self.W + self.b       # (N_b, K)
                Y_hat = softmax(Z)               # (N_b, K)
                Y_true = one_hot(y_b, K)         # (N_b, K)

                # Backward pass (gradients of CE + softmax combined)
                # d(CE+Softmax)/dZ = ŷ - y  (same magic cancellation as binary!)
                dZ = (Y_hat - Y_true) / N_b      # (N_b, K)
                dW = X_b.T @ dZ + self.lambda_ * self.W   # (D, K)
                db = dZ.sum(axis=0)               # (K,)

                self.W -= self.lr * dW
                self.b -= self.lr * db

            # Compute full training loss
            Z_full = X @ self.W + self.b
            Y_hat_full = softmax(Z_full)
            Y_true_full = one_hot(y, K)
            loss = categorical_cross_entropy(Y_true_full, Y_hat_full)
            self.loss_history.append(loss)

            if verbose and epoch % (self.n_epochs // 5) == 0:
                acc = self.score(X, y)
                print(f"  {epoch:>8} | {loss:>10.4f} | {acc:>10.4f}")

        return self

    def predict_proba(self, X):
        Z = X @ self.W + self.b
        return softmax(Z)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return np.mean(self.predict(X) == y.astype(int))


# Generate 3-class dataset (flowers-like)
np.random.seed(20)
N_mc = 300
# 3 classes with different cluster centers
centers = np.array([[-3, 0], [0, 3], [3, 0]])
X_mc = np.vstack([np.random.randn(N_mc//3, 2) + c for c in centers])
y_mc = np.hstack([np.full(N_mc//3, i) for i in range(3)])

# Normalize
X_mc = (X_mc - X_mc.mean(axis=0)) / X_mc.std(axis=0)

# Shuffle
perm = np.random.permutation(N_mc)
X_mc, y_mc = X_mc[perm], y_mc[perm]

n_tr = int(0.8 * N_mc)
X_tr_mc, X_te_mc = X_mc[:n_tr], X_mc[n_tr:]
y_tr_mc, y_te_mc = y_mc[:n_tr], y_mc[n_tr:]

softmax_model = SoftmaxRegression(lr=0.3, n_epochs=200, batch_size=32, lambda_=0.01)
softmax_model.fit(X_tr_mc, y_tr_mc, verbose=True)

print(f"\n  Test accuracy (3-class): {softmax_model.score(X_te_mc, y_te_mc):.4f}")


# =============================================================================
# PART 9: EVALUATION METRICS
# =============================================================================
# THEORY:
# ACCURACY alone is misleading for imbalanced datasets.
# Example: if 95% of emails are not spam, predicting "not spam" always = 95% acc.
#
# CONFUSION MATRIX:
#   TP: predicted 1, actually 1 (True Positive)
#   TN: predicted 0, actually 0 (True Negative)
#   FP: predicted 1, actually 0 (False Positive = Type I error)
#   FN: predicted 0, actually 1 (False Negative = Type II error)
#
# METRICS:
#   Accuracy  = (TP + TN) / (TP + TN + FP + FN)
#   Precision = TP / (TP + FP)  — of predicted positives, how many are correct?
#   Recall    = TP / (TP + FN)  — of actual positives, how many did we catch?
#   F1        = 2 * Precision * Recall / (Precision + Recall)  — harmonic mean
#
# TRADEOFF: Increasing threshold → higher precision, lower recall.
# The ROC curve shows this tradeoff across ALL thresholds.
# AUC (Area Under ROC Curve): 1.0 = perfect, 0.5 = random

section("PART 9: Evaluation Metrics (Beyond Accuracy)")

# Use the binary model from Part 4
y_pred_proba = model.predict_proba(X_test)
y_pred_class = model.predict(X_test)

# Confusion matrix
TP = np.sum((y_pred_class == 1) & (y_test == 1))
TN = np.sum((y_pred_class == 0) & (y_test == 0))
FP = np.sum((y_pred_class == 1) & (y_test == 0))
FN = np.sum((y_pred_class == 0) & (y_test == 1))

print(f"\n  Confusion Matrix:")
print(f"               Predicted 0   Predicted 1")
print(f"  Actual 0   |   {TN:>6}   |   {FP:>6}   |")
print(f"  Actual 1   |   {FN:>6}   |   {TP:>6}   |")

accuracy  = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP + 1e-8)
recall    = TP / (TP + FN + 1e-8)
f1        = 2 * precision * recall / (precision + recall + 1e-8)

print(f"\n  Accuracy  : {accuracy:.4f}")
print(f"  Precision : {precision:.4f}  (of predicted positives, {precision*100:.1f}% are correct)")
print(f"  Recall    : {recall:.4f}  (we caught {recall*100:.1f}% of all actual positives)")
print(f"  F1 Score  : {f1:.4f}  (harmonic mean of P and R)")

# ROC Curve (numerically)
thresholds = np.linspace(0, 1, 101)
tprs, fprs = [], []
for thresh in thresholds:
    y_pred_t = (y_pred_proba >= thresh).astype(int)
    tp = np.sum((y_pred_t == 1) & (y_test == 1))
    tn = np.sum((y_pred_t == 0) & (y_test == 0))
    fp = np.sum((y_pred_t == 1) & (y_test == 0))
    fn = np.sum((y_pred_t == 0) & (y_test == 1))
    tpr = tp / (tp + fn + 1e-8)   # True Positive Rate = Recall
    fpr = fp / (fp + tn + 1e-8)   # False Positive Rate
    tprs.append(tpr)
    fprs.append(fpr)

# AUC via trapezoidal rule
fprs_arr = np.array(fprs[::-1])
tprs_arr = np.array(tprs[::-1])
auc = np.trapezoid(tprs_arr, fprs_arr) if hasattr(np, 'trapezoid') else np.trapz(tprs_arr, fprs_arr)

print(f"\n  ROC AUC: {auc:.4f}  (1.0 = perfect, 0.5 = random classifier)")
print(f"\n  FPR vs TPR at key thresholds:")
print(f"  {'Threshold':>10} | {'FPR':>8} | {'TPR':>8} | {'Precision':>10}")
print(f"  {'-'*45}")
for i in [0, 20, 40, 50, 60, 80, 100]:
    thresh = thresholds[i]
    fpr = fprs[i]
    tpr = tprs[i]
    y_pred_t = (y_pred_proba >= thresh).astype(int)
    tp = np.sum((y_pred_t == 1) & (y_test == 1))
    fp = np.sum((y_pred_t == 1) & (y_test == 0))
    prec = tp / (tp + fp + 1e-8)
    print(f"  {thresh:>10.2f} | {fpr:>8.4f} | {tpr:>8.4f} | {prec:>10.4f}")

# Calibration check: are the predicted probabilities well-calibrated?
subsection("Calibration Check")
print(f"\n  P(predicted prob ∈ bucket) vs actual fraction of positives:")
print(f"  (Perfectly calibrated: if model says 0.7, ~70% should be positive)")
buckets = np.linspace(0, 1, 11)
print(f"  {'P range':>15} | {'Avg pred prob':>15} | {'Actual fraction':>15}")
print(f"  {'-'*50}")
for i in range(len(buckets) - 1):
    lo, hi = buckets[i], buckets[i+1]
    mask = (y_pred_proba >= lo) & (y_pred_proba < hi)
    if mask.sum() > 0:
        avg_pred = y_pred_proba[mask].mean()
        actual_frac = y_test[mask].mean()
        print(f"  [{lo:.1f}, {hi:.1f})    | {avg_pred:>15.4f} | {actual_frac:>15.4f}")


# =============================================================================
# SUMMARY
# =============================================================================

section("PROJECT 3 COMPLETE — Summary")
print("""
  What you built:

  ✅ Sigmoid & why     → maps linear output to probability in (0,1)
  ✅ Cross-entropy      → MLE for classification, beats MSE for probabilities
  ✅ Forward pass       → z = Xw + b → σ(z) → predictions
  ✅ Backward pass      → ∂L/∂w = X^T(ŷ - y)  [clean derivation!]
  ✅ Training loop      → mini-batch GD with analytical gradients
  ✅ Feature engineering→ polynomial features for non-linear boundaries
  ✅ L2 regularization  → prevent overfitting, shrink weights toward zero
  ✅ Softmax regression → multi-class generalization (1-layer neural net)
  ✅ Full metrics        → confusion matrix, P/R/F1, ROC, AUC, calibration

  KEY INSIGHTS:
    Logistic regression IS a 1-layer neural network.
    ∂L/∂z = ŷ - y (for both binary CE+sigmoid and softmax+CCE) — magical!
    This "error signal" flows back through X to update weights.
    Every dense layer in a neural network extends this exact pattern.

  NEXT STEPS (building on this):
    Add hidden layers → multilayer perceptron (MLP)
    Add non-linear activations (ReLU) between layers
    Stack layers: X → [Linear → ReLU] → [Linear → ReLU] → [Linear → Softmax]
    This is a neural network. You already understand the pieces.
""")
