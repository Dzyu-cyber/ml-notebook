# ============================================================
# PHASE 5: ML PROBABILITY
# ============================================================
import numpy as np

# Set seed for consistency
np.random.seed(42)

# ============================================================
# 1. CROSS-ENTROPY LOSS FROM SCRATCH
# ============================================================
print("=" * 60)
print("1. CROSS-ENTROPY LOSS")
print("=" * 60)

def compute_cross_entropy(y_true, y_pred):
    # Clip predictions to prevent log(0) which results in -inf errors
    y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# Mock data: 4 items (1 = Spam, 0 = Real Email)
true_labels = np.array([1, 0, 1, 0])
good_predictions = np.array([0.92, 0.05, 0.88, 0.11])
bad_predictions = np.array([0.12, 0.85, 0.02, 0.90])

loss_good = compute_cross_entropy(true_labels, good_predictions)
loss_bad = compute_cross_entropy(true_labels, bad_predictions)

print(f"Loss for Confident/Correct Predictions: {loss_good:.4f}")
print(f"Loss for Confident/Incorrect Predictions  : {loss_bad:.4f}")


# ============================================================
# 2. GAUSSIAN LIKELIHOOD EXAMPLE
# ============================================================
print("\n" + "=" * 60)
print("2. GAUSSIAN LOG-LIKELIHOOD EVALUATION")
print("=" * 60)

# Observed continuous data points (e.g., weights of components)
observed_data = np.array([10.2, 9.8, 10.5, 10.1, 9.9])

def gaussian_log_likelihood(data, mu, sigma):
    n = len(data)
    # Analytical equation for the log of the Gaussian PDF summed over all points
    term1 = - (n / 2) * np.log(2 * np.pi * sigma**2)
    term2 = - np.sum((data - mu)**2) / (2 * sigma**2)
    return term1 + term2

# Evaluate two competing parameter guesses for the hidden mean (mu)
candidate_mu_1 = 10.1  # Closer to actual data points
candidate_mu_2 = 14.5  # Outlier guess
assumed_sigma = 0.5

log_lik_1 = gaussian_log_likelihood(observed_data, candidate_mu_1, assumed_sigma)
log_lik_2 = gaussian_log_likelihood(observed_data, candidate_mu_2, assumed_sigma)

print(f"Log-Likelihood for candidate mu = 10.1 : {log_lik_1:.4f}")
print(f"Log-Likelihood for candidate mu = 14.5 : {log_lik_2:.4f}")
print("Conclusion: MLE selects mu = 10.1 because it yields a significantly higher log-likelihood value.")


# ============================================================
# 3. SIMPLE NAIVE BAYES CLASSIFIER FROM SCRATCH
# ============================================================
print("\n" + "=" * 60)
print("3. NAIVE BAYES CLASSIFIER")
print("=" * 60)

class SimpleNaiveBayes:
    def fit(self, X, y):
        # Calculate base class priors P(Y)
        self.classes = np.unique(y)
        self.priors = {c: np.mean(y == c) for c in self.classes}
        
        # Calculate conditional feature stats: Mean and Variance for each class
        self.stats = {}
        for c in self.classes:
            X_c = X[y == c]
            self.stats[c] = {
                'mean': np.mean(X_c, axis=0),
                'var': np.var(X_c, axis=0) + 1e-9 # Add epsilon to prevent divide-by-zero
            }
            
    def _calculate_likelihood(self, x, mean, var):
        # Gaussian PDF formula to evaluate feature likelihoods
        eps = 1e-9
        coeff = 1.0 / np.sqrt(2.0 * np.pi * var + eps)
        exponent = np.exp(-((x - mean)**2) / (2.0 * var + eps))
        return coeff * exponent

    def predict(self, x_input):
        posteriors = {}
        for c in self.classes:
            # Start with log of prior: log(P(Class))
            log_posterior = np.log(self.priors[c])
            
            # Fetch precomputed mean and variance metrics
            means = self.stats[c]['mean']
            vars = self.stats[c]['var']
            
            # Sum up logs of independent feature likelihoods: sum(log(P(Feature_i | Class)))
            for i in range(len(x_input)):
                likelihood = self._calculate_likelihood(x_input[i], means[i], vars[i])
                log_posterior += np.log(likelihood + 1e-15) # Add small epsilon
                
            posteriors[c] = log_posterior
            
        # Select the class index that maximized the posterior log probability value
        return max(posteriors, key=posteriors.get)

# Synthetic ML Data: 4 samples, 2 continuous features (e.g., [Age, Income Score])
X_train = np.array([
    [25, 80],
    [45, 85],
    [22, 20],
    [50, 15]
])
y_train = np.array([1, 1, 0, 0]) # 1 = Premium User, 0 = Free User

# Initialize and train our manual classifier
nb_model = SimpleNaiveBayes()
nb_model.fit(X_train, y_train)

# Predict status for a completely new user feature vector
new_user = np.array([23, 75])
predicted_class = nb_model.predict(new_user)

print(f"New User Features                 : {new_user}")
print(f"Predicted User Class Subscription : Class {predicted_class} (Matches training profiles closely)")
print("=" * 60)