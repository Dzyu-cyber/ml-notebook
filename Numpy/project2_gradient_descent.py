# =============================================================================
# PROJECT 2 — GRADIENT DESCENT FROM SCRATCH
# =============================================================================
# PURPOSE:
#   Gradient descent is the ENGINE of all modern ML. Every neural network,
#   every LLM, every diffusion model is trained with some variant of it.
#   You MUST understand it deeply — not just "update weights by gradient."
#
# WHAT YOU'LL IMPLEMENT:
#   1. Calculus refresher: numerical vs analytical gradients
#   2. Gradient descent on a simple function (visualize loss landscape)
#   3. Vanilla gradient descent for linear regression
#   4. Stochastic Gradient Descent (SGD) + Mini-batch SGD
#   5. Gradient descent with momentum
#   6. AdaGrad, RMSProp, Adam (the optimizer you'll use in every neural net)
#   7. Learning rate analysis (too high, too low, just right)
#   8. The "vanishing gradient" intuition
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
# PART 1: WHAT IS A GRADIENT?
# =============================================================================
# THEORY:
# The gradient of a scalar function f(x₁, x₂, ..., xₙ) is the vector of
# all partial derivatives:
#   ∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]
#
# KEY PROPERTY: The gradient ALWAYS points in the direction of steepest ascent.
# To MINIMIZE f, we step in the OPPOSITE direction: -∇f.
#
# Update rule: x ← x - α * ∇f(x)
#   where α (alpha) = learning rate (step size)
#
# The learning rate is one of the MOST IMPORTANT hyperparameters in ML.
#   Too large  → oscillates, diverges
#   Too small  → converges but extremely slowly
#   Just right → smooth convergence

section("PART 1: Understanding Gradients")

# --- Numerical Gradient (finite differences) ---
# THEORY: We can APPROXIMATE the gradient without calculus:
#   df/dx ≈ [f(x + ε) - f(x - ε)] / (2ε)
# This is the "centered difference" formula.
# In practice, we compute ANALYTICAL gradients (faster, exact), but
# numerical gradients are used to VERIFY that your backprop is correct.
# This is called "gradient checking."
def numerical_gradient(f, x, eps=1e-5):
    """
    Compute gradient of f at x using central differences.
    f: function R^n → R
    x: numpy array
    """
    grad = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        x_plus  = x.copy().astype(float); x_plus[i]  += eps
        x_minus = x.copy().astype(float); x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    return grad

# Test on f(x, y) = x² + y²  →  ∇f = [2x, 2y]
def f_simple(x):
    return x[0]**2 + x[1]**2

def grad_f_simple(x):
    return 2 * x   # analytical gradient

x_test = np.array([3.0, -4.0])
grad_num = numerical_gradient(f_simple, x_test)
grad_ana = grad_f_simple(x_test)
print(f"\n  f(x,y) = x² + y² at x={x_test}")
print(f"  Numerical gradient : {grad_num}")
print(f"  Analytical gradient: {grad_ana}")
print(f"  Relative error     : {np.linalg.norm(grad_num - grad_ana) / np.linalg.norm(grad_ana):.2e}")

# Test on more complex function: f(x,y) = sin(x) + cos(y) + x*y
def f_complex(x):
    return np.sin(x[0]) + np.cos(x[1]) + x[0] * x[1]

def grad_f_complex(x):
    return np.array([np.cos(x[0]) + x[1],
                     -np.sin(x[1]) + x[0]])

x_test2 = np.array([1.0, 2.0])
grad_num2 = numerical_gradient(f_complex, x_test2)
grad_ana2 = grad_f_complex(x_test2)
print(f"\n  f(x,y) = sin(x) + cos(y) + xy at x={x_test2}")
print(f"  Numerical gradient : {grad_num2.round(6)}")
print(f"  Analytical gradient: {grad_ana2.round(6)}")
print(f"  Relative error     : {np.linalg.norm(grad_num2 - grad_ana2) / np.linalg.norm(grad_ana2):.2e}")


# =============================================================================
# PART 2: GRADIENT DESCENT ON A 1D FUNCTION
# =============================================================================
# THEORY:
# We minimize f(x) by iteratively moving against the gradient.
# This is PURE gradient descent — one variable, visualized step-by-step.

section("PART 2: Gradient Descent on 1D Function")

# f(x) = x⁴ - 3x³ + 2 (a non-convex function with local minima)
def f1d(x):
    return x**4 - 3*x**3 + 2

def grad_f1d(x):
    return 4*x**3 - 9*x**2   # analytical derivative

subsection("Visualizing the Loss Landscape")
x_range = np.linspace(-1, 3.5, 200)
f_values = f1d(x_range)
print(f"\n  f(x) = x⁴ - 3x³ + 2")
print(f"  Global minimum approx at x = {x_range[np.argmin(f_values)]:.3f}, f = {f_values.min():.3f}")

# Gradient descent with different starting points and learning rates
def gradient_descent_1d(start, lr, n_steps=50):
    x = float(start)
    history = [x]
    for _ in range(n_steps):
        x = x - lr * grad_f1d(x)
        history.append(x)
    return np.array(history)

print(f"\n  Gradient Descent runs from different starting points:")
print(f"  {'Start':>6} | {'LR':>6} | {'Final x':>8} | {'Final f':>8} | {'Converged?':>10}")
print(f"  {'-'*55}")
configs = [(0.0, 0.01), (0.0, 0.1), (0.0, 0.5), (2.0, 0.01), (3.0, 0.01)]
for start, lr in configs:
    hist = gradient_descent_1d(start, lr, n_steps=100)
    final_x = hist[-1]
    final_f = f1d(final_x)
    converged = not (np.isnan(final_x) or np.isinf(final_x))
    print(f"  {start:>6.1f} | {lr:>6.3f} | {final_x:>8.4f} | {final_f:>8.4f} | {'✅' if converged else '❌ diverged':>10}")

subsection("Step-by-Step Descent (lr=0.01, start=0)")
hist = gradient_descent_1d(0.0, lr=0.01, n_steps=10)
print(f"  {'Step':>4} | {'x':>8} | {'f(x)':>10} | {'gradient':>10}")
print(f"  {'-'*45}")
for i, x in enumerate(hist):
    g = grad_f1d(x)
    print(f"  {i:>4} | {x:>8.4f} | {f1d(x):>10.4f} | {g:>10.4f}")


# =============================================================================
# PART 3: LINEAR REGRESSION WITH GRADIENT DESCENT
# =============================================================================
# THEORY:
# Hypothesis: ŷ = X @ θ    (matrix form: one prediction per sample)
# Loss (MSE): L(θ) = (1/N) * ||y - X @ θ||²
# Gradient:   ∇L = (2/N) * X^T @ (X @ θ - y)
#
# Update rule:  θ ← θ - α * ∇L
#
# DERIVATION of gradient (chain rule in matrix form):
#   L = (1/N) * (Xθ - y)^T (Xθ - y)
#   dL/dθ = (2/N) * X^T (Xθ - y)
#
# Intuition: X^T @ error projects the error BACK through the data matrix.

section("PART 3: Linear Regression with Gradient Descent")

# Generate dataset: y = 2x₁ + 3x₂ - 1 + noise
np.random.seed(0)
N, D = 100, 2
X_raw = np.random.randn(N, D)
true_theta = np.array([-1.0, 2.0, 3.0])   # [bias, w1, w2]
noise = 0.5 * np.random.randn(N)
X_design = np.hstack([np.ones((N, 1)), X_raw])   # add bias column
y_data = X_design @ true_theta + noise

print(f"\n  Dataset: N={N} samples, D={D} features")
print(f"  True parameters: bias={true_theta[0]}, w1={true_theta[1]}, w2={true_theta[2]}")

# Closed-form solution for comparison
theta_exact, _, _, _ = np.linalg.lstsq(X_design, y_data, rcond=None)
print(f"  Closed-form solution: {theta_exact.round(4)}")

# --- Implement Batch Gradient Descent ---
def mse_loss(theta, X, y):
    residuals = X @ theta - y
    return np.mean(residuals**2)

def mse_gradient(theta, X, y):
    N = len(y)
    residuals = X @ theta - y
    return (2.0 / N) * (X.T @ residuals)

# Initialize
theta_gd = np.zeros(D + 1)   # [bias, w1, w2] = [0, 0, 0]
lr_gd = 0.1
n_epochs = 200
loss_history = []

print(f"\n  Batch Gradient Descent (lr={lr_gd}, {n_epochs} epochs):")
print(f"  {'Epoch':>6} | {'Loss':>10} | {'theta':>35}")
print(f"  {'-'*60}")
for epoch in range(n_epochs):
    loss = mse_loss(theta_gd, X_design, y_data)
    loss_history.append(loss)
    grad = mse_gradient(theta_gd, X_design, y_data)
    theta_gd = theta_gd - lr_gd * grad

    if epoch in [0, 1, 4, 9, 49, 99, 199]:
        print(f"  {epoch:>6} | {loss:>10.4f} | {np.array2string(theta_gd, precision=4)}")

print(f"\n  Final theta (GD)   : {theta_gd.round(4)}")
print(f"  True theta         : {true_theta}")
print(f"  Closed-form theta  : {theta_exact.round(4)}")
print(f"  Final MSE          : {mse_loss(theta_gd, X_design, y_data):.4f}")


# =============================================================================
# PART 4: STOCHASTIC & MINI-BATCH GRADIENT DESCENT
# =============================================================================
# THEORY:
# BATCH GD: Use ALL N samples to compute one gradient update.
#   - Exact gradient direction
#   - Very slow for large datasets (N could be millions)
#
# STOCHASTIC GD (SGD): Use 1 random sample per update.
#   - Very noisy gradient → erratic path
#   - Very fast per update, but needs many steps
#   - Noise can actually HELP escape local minima (regularization effect)
#
# MINI-BATCH GD: Use B samples (e.g., B=32) per update.
#   - Balance between speed and accuracy
#   - Can parallelize on GPU (this is why batch sizes are powers of 2)
#   - This is what you ALWAYS use in practice.
#
# NOTE ON NOISE:
#   SGD's noisy gradient has a regularizing effect — it prevents the model
#   from overfitting to any particular subset of data. This is part of why
#   SGD-trained neural networks often generalize better than Adam.

section("PART 4: SGD and Mini-Batch GD")

def run_gd_variant(X, y, theta_init, lr, n_epochs, batch_size=None, verbose=True):
    """
    Run gradient descent variant.
    batch_size=None → full batch GD
    batch_size=1    → SGD
    batch_size=B    → mini-batch GD
    """
    theta = theta_init.copy()
    N = len(y)
    loss_hist = []
    for epoch in range(n_epochs):
        # Shuffle data at each epoch (important for SGD/mini-batch)
        perm = np.random.permutation(N)
        X_shuffled = X[perm]
        y_shuffled = y[perm]

        if batch_size is None:
            # Full batch
            grad = mse_gradient(theta, X, y)
            theta -= lr * grad
        else:
            # Mini-batch or SGD
            for i in range(0, N, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                grad = mse_gradient(theta, X_batch, y_batch)
                theta -= lr * grad

        loss_hist.append(mse_loss(theta, X, y))
    return theta, loss_hist

theta_init = np.zeros(D + 1)

print(f"\n  Comparing GD variants over {50} epochs:")
print(f"  {'Variant':>20} | {'Final Loss':>12} | {'Final theta'}")
print(f"  {'-'*65}")

variants = [
    ("Full Batch GD",  None, 0.1,   50),
    ("Mini-Batch (32)", 32, 0.05,   50),
    ("Mini-Batch (8)",   8, 0.03,   50),
    ("SGD (batch=1)",    1, 0.01,   50),
]
for name, bs, lr_v, ep in variants:
    np.random.seed(42)
    theta_v, losses = run_gd_variant(X_design, y_data, theta_init, lr_v, ep, batch_size=bs)
    print(f"  {name:>20} | {losses[-1]:>12.4f} | {np.array2string(theta_v, precision=3)}")

# Loss variance comparison (SGD should be noisier)
print(f"\n  Loss variance in last 20 epochs (measures 'noisiness'):")
for name, bs, lr_v, ep in variants:
    np.random.seed(42)
    _, losses = run_gd_variant(X_design, y_data, theta_init, lr_v, ep, batch_size=bs)
    print(f"  {name:>20} variance = {np.var(losses[-20:]):.6f}")


# =============================================================================
# PART 5: LEARNING RATE ANALYSIS
# =============================================================================
# THEORY: The learning rate is the most important hyperparameter.
# Typical values: 0.001 (Adam), 0.01-0.1 (SGD)
# Learning rate schedules are used in practice (step decay, cosine annealing).

section("PART 5: Learning Rate Analysis")

lrs = [1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0, 5.0]
print(f"\n  Effect of learning rate (Batch GD, 100 epochs):")
print(f"  {'LR':>8} | {'Final Loss':>12} | {'Converged':>10} | {'Speed':>15}")
print(f"  {'-'*58}")
for lr_test in lrs:
    np.random.seed(42)
    theta_v = np.zeros(D + 1)
    losses = []
    converged = True
    for _ in range(100):
        loss = mse_loss(theta_v, X_design, y_data)
        if np.isnan(loss) or np.isinf(loss) or loss > 1e10:
            converged = False
            break
        losses.append(loss)
        grad = mse_gradient(theta_v, X_design, y_data)
        theta_v -= lr_test * grad

    if converged and losses:
        speed = "slow" if losses[-1] > 1.0 else ("fast" if losses[-1] < 0.4 else "medium")
        print(f"  {lr_test:>8.4f} | {losses[-1]:>12.4f} | {'✅':>10} | {speed:>15}")
    else:
        print(f"  {lr_test:>8.4f} | {'DIVERGED':>12} | {'❌':>10} | {'diverged':>15}")


# =============================================================================
# PART 6: MOMENTUM
# =============================================================================
# THEORY:
# Problem with vanilla GD: it oscillates in "narrow valleys" (high curvature).
# Momentum adds a "velocity" term that accumulates gradient history.
#
# Update rules:
#   v ← β * v - α * ∇L     (update velocity)
#   θ ← θ + v               (update parameters)
#
# β is the momentum coefficient (typically 0.9).
# Intuition: a ball rolling down a hill — it builds up speed in consistent
# directions and dampens oscillations.
#
# Benefits:
#   - Faster convergence in consistent gradient directions
#   - Reduced oscillation in high-curvature directions
#   - Can escape shallow local minima due to "inertia"

section("PART 6: Momentum Optimizer")

def sgd_momentum(X, y, lr=0.01, beta=0.9, n_epochs=100, batch_size=32):
    theta = np.zeros(X.shape[1])
    velocity = np.zeros_like(theta)   # Initialize velocity to zero
    N = len(y)
    losses = []
    for epoch in range(n_epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i+batch_size]
            grad = mse_gradient(theta, X[idx], y[idx])
            # Momentum update
            velocity = beta * velocity - lr * grad
            theta    = theta + velocity
        losses.append(mse_loss(theta, X, y))
    return theta, losses

print(f"\n  Comparing SGD vs SGD+Momentum (32 samples/batch, 100 epochs):")
np.random.seed(42)
theta_sgd,  losses_sgd  = run_gd_variant(X_design, y_data, np.zeros(D+1), lr=0.01, n_epochs=100, batch_size=32)
np.random.seed(42)
theta_mom,  losses_mom  = sgd_momentum(X_design, y_data, lr=0.01, beta=0.9, n_epochs=100, batch_size=32)

print(f"  {'Optimizer':>20} | {'Final Loss':>12} | {'Min Loss':>10}")
print(f"  {'-'*48}")
print(f"  {'SGD':>20} | {losses_sgd[-1]:>12.4f} | {min(losses_sgd):>10.4f}")
print(f"  {'SGD+Momentum(β=0.9)':>20} | {losses_mom[-1]:>12.4f} | {min(losses_mom):>10.4f}")

# Show epoch-by-epoch comparison for first 20 epochs
print(f"\n  {'Epoch':>6} | {'SGD Loss':>10} | {'Mom Loss':>10}")
print(f"  {'-'*32}")
for ep in [0, 4, 9, 19, 49, 99]:
    print(f"  {ep:>6} | {losses_sgd[ep]:>10.4f} | {losses_mom[ep]:>10.4f}")


# =============================================================================
# PART 7: ADAM OPTIMIZER
# =============================================================================
# THEORY:
# Adam = Adaptive Moment Estimation (Kingma & Ba, 2014 — ~200,000 citations)
# Combines momentum (1st moment) with adaptive learning rates (2nd moment).
#
# Maintains:
#   m_t = β₁ * m_{t-1} + (1-β₁) * g_t       ← 1st moment (mean of gradients)
#   v_t = β₂ * v_{t-1} + (1-β₂) * g_t²      ← 2nd moment (uncentered variance)
#
# Bias correction (because m and v start at 0):
#   m̂_t = m_t / (1 - β₁^t)
#   v̂_t = v_t / (1 - β₂^t)
#
# Update:
#   θ ← θ - α * m̂_t / (√v̂_t + ε)
#
# Intuition:
#   - Dividing by √v̂_t ADAPTS the learning rate per parameter.
#   - Parameters with large gradients get smaller effective LR (stabilizes).
#   - Parameters with small gradients get larger effective LR (speeds up).
#   - This means you rarely need to tune LR extensively with Adam.
#
# Default hyperparameters: α=0.001, β₁=0.9, β₂=0.999, ε=1e-8
# These work well across virtually all problems.

section("PART 7: Adam Optimizer from Scratch")

def adam(X, y, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8,
         n_epochs=100, batch_size=32):
    theta = np.zeros(X.shape[1])
    m = np.zeros_like(theta)   # 1st moment vector (biased)
    v = np.zeros_like(theta)   # 2nd moment vector (biased)
    t = 0                       # time step (for bias correction)
    N = len(y)
    losses = []

    for epoch in range(n_epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            t += 1   # increment time step
            idx = perm[i:i+batch_size]
            g = mse_gradient(theta, X[idx], y[idx])

            # Update biased moment estimates
            m = beta1 * m + (1 - beta1) * g           # momentum
            v = beta2 * v + (1 - beta2) * (g ** 2)   # RMS of gradients

            # Bias correction — crucial in early steps when m,v ≈ 0
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)

            # Update parameters
            theta -= lr * m_hat / (np.sqrt(v_hat) + eps)

        losses.append(mse_loss(theta, X, y))
    return theta, losses

np.random.seed(42)
theta_adam, losses_adam = adam(X_design, y_data, lr=0.01, n_epochs=100, batch_size=32)

print(f"\n  Adam vs SGD vs Momentum (100 epochs, 32 batch):")
print(f"  {'Optimizer':>22} | {'Final Loss':>12} | {'Min Loss':>10} | {'Epochs to <0.5':>14}")
print(f"  {'-'*65}")
def epochs_to_threshold(losses, threshold=0.5):
    for i, l in enumerate(losses):
        if l < threshold:
            return i
    return float('inf')

np.random.seed(42)
theta_sgd2, losses_sgd2 = run_gd_variant(X_design, y_data, np.zeros(D+1), lr=0.01, n_epochs=100, batch_size=32)
np.random.seed(42)
theta_mom2, losses_mom2 = sgd_momentum(X_design, y_data, lr=0.01, beta=0.9, n_epochs=100, batch_size=32)
np.random.seed(42)
theta_ad2, losses_ad2 = adam(X_design, y_data, lr=0.01, n_epochs=100, batch_size=32)

for name, losses in [("SGD", losses_sgd2), ("Momentum(β=0.9)", losses_mom2), ("Adam", losses_ad2)]:
    ep = epochs_to_threshold(losses, threshold=0.5)
    print(f"  {name:>22} | {losses[-1]:>12.4f} | {min(losses):>10.4f} | {ep:>14}")

print(f"\n  Final theta comparison:")
print(f"  True theta: {true_theta}")
print(f"  SGD theta : {theta_sgd2.round(3)}")
print(f"  Mom theta : {theta_mom2.round(3)}")
print(f"  Adam theta: {theta_ad2.round(3)}")


# =============================================================================
# PART 8: VANISHING GRADIENT INTUITION
# =============================================================================
# THEORY:
# In deep networks, gradients are multiplied together during backpropagation.
# If each layer has gradient ~0.1, after 10 layers: 0.1^10 = 1e-10 → ~0.
# The early layers learn NOTHING because their gradients vanish.
#
# This was the key problem that prevented training deep networks before 2010.
# Solutions: ReLU activation, skip connections (ResNet), batch normalization,
#            gradient clipping, careful initialization.

section("PART 8: Vanishing Gradient Intuition")

# Simulate gradient flowing backward through N layers
# Each layer multiplies the gradient by a factor (the local derivative)
def simulate_gradient_flow(n_layers, per_layer_grad_factor):
    """
    Simulate how a gradient of 1.0 changes as it flows backward.
    per_layer_grad_factor: gradient multiplier at each layer
    """
    gradient = 1.0
    for layer in range(n_layers):
        gradient *= per_layer_grad_factor
    return gradient

print(f"\n  Gradient magnitude at layer 1 (input layer) given gradient=1.0 at output:")
print(f"  {'Depth':>8} | {'σ deriv (max≈0.25)':>20} | {'ReLU deriv (≈1.0)':>20} | {'Batch Norm (≈1.0)':>20}")
print(f"  {'-'*75}")

for n_layers in [1, 5, 10, 20, 50]:
    grad_sigmoid = simulate_gradient_flow(n_layers, 0.25)    # sigmoid saturates
    grad_relu    = simulate_gradient_flow(n_layers, 1.0)     # ReLU preserves gradient
    grad_bn      = simulate_gradient_flow(n_layers, 0.99)    # batch norm helps
    print(f"  {n_layers:>8} | {grad_sigmoid:>20.2e} | {grad_relu:>20.4f} | {grad_bn:>20.4f}")

print(f"""
  KEY INSIGHTS:
    σ(x) has max derivative 0.25 → gradients shrink exponentially with depth.
    ReLU has derivative 1.0 for x>0 → gradient passes through unchanged.
    This is why ReLU was revolutionary — it enabled training deep networks!
    Residual connections (ResNet) add a direct gradient highway: dL/dx += 1.
""")

# =============================================================================
# PART 9: GRADIENT CHECKING (verifying your backprop)
# =============================================================================
# THEORY:
# When you implement backpropagation, bugs are easy to introduce.
# Gradient checking numerically verifies your analytic gradients.
# Algorithm:
#   1. Compute gradients analytically: grad_analytic
#   2. Compute gradients numerically: grad_numeric (finite differences)
#   3. Compute relative error: ||grad_a - grad_n|| / (||grad_a|| + ||grad_n||)
#   4. If error < 1e-5: probably correct. If > 1e-3: there's a bug.

section("PART 9: Gradient Checking")

def loss_for_grad_check(theta, X, y):
    return mse_loss(theta, X, y)

def grad_for_grad_check(theta, X, y):
    return mse_gradient(theta, X, y)

# Use small dataset for speed
np.random.seed(0)
X_check = X_design[:10]
y_check = y_data[:10]
theta_check = np.random.randn(D + 1) * 0.1

# Analytic gradient
g_analytic = grad_for_grad_check(theta_check, X_check, y_check)

# Numerical gradient
g_numeric = numerical_gradient(
    lambda t: loss_for_grad_check(t, X_check, y_check),
    theta_check
)

# Relative error
rel_error = np.linalg.norm(g_analytic - g_numeric) / (
    np.linalg.norm(g_analytic) + np.linalg.norm(g_numeric) + 1e-8
)
print(f"\n  Analytic gradient : {g_analytic.round(6)}")
print(f"  Numeric gradient  : {g_numeric.round(6)}")
print(f"  Relative error    : {rel_error:.2e}")
print(f"  Gradient check    : {'✅ PASSED' if rel_error < 1e-5 else '❌ FAILED'}")
print(f"\n  Rule of thumb:")
print(f"    < 1e-7 : great, almost certainly correct")
print(f"    < 1e-5 : acceptable")
print(f"    > 1e-3 : something is wrong")


# =============================================================================
# SUMMARY
# =============================================================================

section("PROJECT 2 COMPLETE — Summary")
print("""
  What you built:

  ✅ Numerical gradient  → verify analytic backprop (gradient check)
  ✅ GD on 1D function   → visualized loss landscapes, local minima
  ✅ Linear regression   → derive and implement gradient analytically
  ✅ Batch / SGD / mini  → understand the tradeoffs in practice
  ✅ LR analysis         → too high → diverge, too low → slow
  ✅ Momentum            → escape oscillations, faster convergence
  ✅ Adam                → adaptive LR per parameter, the standard optimizer
  ✅ Vanishing gradients → why ReLU and residual connections exist

  MENTAL MODEL for optimization:
    ∇L  = direction to steepest ascent (we go -∇L)
    α   = how far to step (learning rate)
    m   = past gradient direction (momentum)
    v   = past gradient magnitude (adaptive scaling)
    Adam = use m/√v → normalized step in consistent direction

  This is the ENGINE of ALL modern ML. Every neural network you train
  runs this loop: forward pass → compute loss → backprop → optimizer step.
""")
