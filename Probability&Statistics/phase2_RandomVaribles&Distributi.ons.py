# ============================================================
# PHASE 2: RANDOM VARIABLES & DISTRIBUTIONS
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

# Set seed for reproducible distribution samples
np.random.seed(42)
num_samples = 10000

print("=" * 60)
print("GENERATING DISTRIBUTION SAMPLES USING NUMPY")
print("=" * 60)

# 1. Bernoulli Distribution (p = 0.3)
# Note: Binomial with n=1 is mathematically identical to a Bernoulli trial
p_bernoulli = 0.3
bernoulli_samples = np.random.binomial(n=1, p=p_bernoulli, size=num_samples)
print(f"Bernoulli Samples (First 15): {bernoulli_samples[:15]}")
print(f"Empirical Success Rate      : {np.mean(bernoulli_samples):.4f} (Target: {p_bernoulli})")

# 2. Binomial Distribution (n = 10 trials, p = 0.5 success chance)
n_binomial, p_binomial = 10, 0.5
binomial_samples = np.random.binomial(n=n_binomial, p=p_binomial, size=num_samples)
print(f"\nBinomial Samples (First 15) : {binomial_samples[:15]}")
print(f"Empirical Mean              : {np.mean(binomial_samples):.4f} (Target: {n_binomial * p_binomial})")

# 3. Gaussian (Normal) Distribution (Mean = 0, Std Dev = 1)
mu, sigma = 0, 1
gaussian_samples = np.random.normal(loc=mu, scale=sigma, size=num_samples)
print(f"\nGaussian Samples (First 5)  : {gaussian_samples[:5]}")
print(f"Empirical Mean | Std Dev    : {np.mean(gaussian_samples):.4f} | {np.std(gaussian_samples):.4f}")


# ============================================================
# PLOTTING THE DISTRIBUTIONS
# ============================================================
print("\n" + "=" * 60)
print("RENDERING PLOTS...")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot Bernoulli
axes[0].hist(bernoulli_samples, bins=[-0.5, 0.5, 1.5], rwidth=0.4, color='skyblue', edgecolor='black', density=True)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(['Failure (0)', 'Success (1)'])
axes[0].set_title(f"Bernoulli Distribution (p={p_bernoulli})")
axes[0].set_ylabel("Probability Density")

# Plot Binomial
axes[1].hist(binomial_samples, bins=np.arange(-0.5, n_binomial + 1.5, 1), rwidth=0.7, color='lightgreen', edgecolor='black', density=True)
axes[1].set_xticks(range(0, n_binomial + 1, 2))
axes[1].set_title(f"Binomial Distribution (n={n_binomial}, p={p_binomial})")

# Plot Gaussian
count, bins, ignored = axes[2].hist(gaussian_samples, bins=50, color='salmon', edgecolor='black', density=True, alpha=0.7)
# Overlay analytical curve
axes[2].plot(bins, 1/(sigma * np.sqrt(2 * np.pi)) * np.exp(- (bins - mu)**2 / (2 * sigma**2)), lw=2.5, color='darkred')
axes[2].set_title(f"Gaussian Distribution ($\mu$={mu}, $\sigma$={sigma})")

plt.tight_layout()
print("Plots successfully rendered. Use plt.show() to view locally.")
plt.show()