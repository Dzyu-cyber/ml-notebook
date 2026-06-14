# ============================================================
# PROJECT 1: PROBABILITY & STATISTICS NOTEBOOK
# ============================================================
import numpy as np

print("=" * 60)
print("PROJECT 1: CORE MATH FOUNDATIONS")
print("=" * 60)

# ------------------------------------------------------------
# 1. Bayes' Theorem Example
# ------------------------------------------------------------
print("\n--- 1. Bayes' Theorem (Medical Diagnosis Engine) ---")
# P(Disease) = 1% baseline risk
p_disease = 0.01
p_no_disease = 0.99

# Test Accuracy
p_positive_given_disease = 0.99  # Sensitivity
p_positive_given_no_disease = 0.05  # False Positive Rate

# Law of Total Probability for Evidence: P(Positive)
p_positive = (p_positive_given_disease * p_disease) + (p_positive_given_no_disease * p_no_disease)

# Posterior: P(Disease | Positive)
p_disease_given_positive = (p_positive_given_disease * p_disease) / p_positive

print(f"Prior Baseline Risk P(Disease): {p_disease * 100}%")
print(f"Calculated Total Test Positive Evidence P(Positive): {p_positive * 100:.2f}%")
print(f"POSTERIOR P(Disease | Positive): {p_disease_given_positive * 100:.2f}%")
print("Insight: Due to false positives, a positive test only means a 16.64% actual chance of disease.")


# ------------------------------------------------------------
# 2. Distributions & Stats (Expectation, Variance, Correlation)
# ------------------------------------------------------------
print("\n--- 2. Joint Feature Tracking & Statistics ---")
np.random.seed(42)
N = 10000

# Continuous uniform distribution representing raw engine sensor readings
sensor_input = np.random.uniform(low=10.0, high=50.0, size=N)

# Dependent output representing calculated heat output + normal random noise
heat_output = (sensor_input * 2.5) + np.random.normal(loc=0.0, scale=15.0, size=N)

# Expectation Calculations
E_sensor = np.mean(sensor_input)
E_heat = np.mean(heat_output)

# Variance & Standard Deviation Calculations
Var_sensor = np.var(sensor_input)
Std_sensor = np.std(sensor_input)

# Mathematical confirmation check: Var(X) = E[(X - E[X])^2]
manual_var_sensor = np.mean((sensor_input - E_sensor) ** 2)

# Covariance & Correlation Calculations
cov_matrix = np.cov(sensor_input, heat_output)
cov_xy = cov_matrix[0, 1]
corr_matrix = np.corrcoef(sensor_input, heat_output)
corr_xy = corr_matrix[0, 1]

print(f"Expected Sensor Value E[X]       : {E_sensor:.4f}")
print(f"Expected Heat Value E[Y]         : {E_heat:.4f}")
print(f"Sensor Variance Var(X)           : {Var_sensor:.4f}")
print(f"Is NumPy Var == Manual Expected Var? : {np.isclose(Var_sensor, manual_var_sensor)}")
print(f"Extracted Covariance(X, Y)       : {cov_xy:.4f}")
print(f"Extracted Pearson Correlation r  : {corr_xy:.4f}")
print("=" * 60)