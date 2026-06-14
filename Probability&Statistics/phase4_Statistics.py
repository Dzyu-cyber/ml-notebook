# ============================================================
# PHASE 4: STATISTICS FOR ML
# ============================================================
import numpy as np
import scipy.stats as stats

# Set seed for reproducibility
np.random.seed(42)

print("=" * 60)
print("1. CREATING A POPULATION VS. DRAWING A SAMPLE")
print("=" * 60)

# Simulate a massive, non-normal population (e.g., user session lengths)
# This distribution is heavily skewed right
population = np.random.exponential(scale=12, size=100000)
true_population_mean = np.mean(population)

print(f"True Population Mean (Usually unseeable): {true_population_mean:.4f}")

# Draw a random sample of 200 users from this population
sample_size = 200
sample = np.random.choice(population, size=sample_size, replace=False)

sample_mean = np.mean(sample)
sample_std = np.std(sample, ddof=1)  # ddof=1 provides unbiased sample standard deviation

print(f"Sample Size                              : {sample_size}")
print(f"Sample Mean (Point Estimate)             : {sample_mean:.4f}")


print("\n" + "=" * 60)
print("2. ESTIMATING CONFIDENCE INTERVALS (95%)")
print("=" * 60)

# Formula for Standard Error of the Mean (SEM) = s / sqrt(n)
standard_error = sample_std / np.sqrt(sample_size)

# For a 95% confidence interval, we determine the critical Z-score (approx 1.96)
confidence_level = 0.95
z_critical = stats.norm.ppf((1 + confidence_level) / 2)

# Calculate Margin of Error
margin_of_error = z_critical * standard_error

# Determine Interval Bounds
lower_bound = sample_mean - margin_of_error
upper_bound = sample_mean + margin_of_error

print(f"Critical Z-score for 95% Confidence      : {z_critical:.4f}")
print(f"Calculated Margin of Error               : {margin_of_error:.4f}")
print(f"95% Confidence Interval                  : [{lower_bound:.4f} to {upper_bound:.4f}]")

# Check if our interval captured the hidden truth
captured = lower_bound <= true_population_mean <= upper_bound
print(f"Did our interval catch the True Mean?    : {captured}")
print("\nStatistical Takeaway: We can state with 95% confidence that the true\n"
      "population mean falls within our calculated range boundaries.")
print("=" * 60)