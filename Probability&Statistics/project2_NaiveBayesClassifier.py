# ============================================================
# PROJECT 2: NAIVE BAYES CLASSIFIER FROM SCRATCH
# ============================================================
import numpy as np

class GaussianNaiveBayesFromScratch:
    def fit(self, X, y):
        """ Trains the classifier by extracting category metrics """
        self.classes = np.unique(y)
        self.class_priors = {}
        self.class_stats = {}
        
        total_samples = len(y)
        
        for c in self.classes:
            # Isolate rows containing only current class label
            X_c = X[y == c]
            
            # P(Class) = Count of Class / Total Counts
            self.class_priors[c] = len(X_c) / total_samples
            
            # Track explicit column-wise mean and variance details for features
            self.class_stats[c] = {
                'mean': np.mean(X_c, axis=0),
                'var': np.var(X_c, axis=0) + 1e-9  # Epsilon cushion protects against 0 variance
            }
            
    def _calculate_gaussian_probability(self, x, mean, var):
        """ Evaluates continuous features via the Gaussian probability equation """
        exponent = np.exp(-((x - mean) ** 2) / (2 * var))
        coefficient = 1.0 / np.sqrt(2 * np.pi * var)
        return coefficient * exponent

    def predict(self, X_test):
        """ Returns explicit class selections for input arrays """
        predictions = [self._predict_single_sample(x) for x in X_test]
        return np.array(predictions)

    def _predict_single_sample(self, x):
        posteriors = {}
        
        for c in self.classes:
            # Start with log of class prior probability: log( P(C) )
            log_posterior = np.log(self.class_priors[c])
            
            means = self.class_stats[c]['mean']
            variances = self.class_stats[c]['var']
            
            # Sum up independent feature log likelihoods: sum( log( P(x_i | C) ) )
            for i in range(len(x)):
                p_x_i_given_c = self._calculate_gaussian_probability(x[i], means[i], variances[i])
                log_posterior += np.log(p_x_i_given_c + 1e-15)  # Epsilon cushion protects against log(0)
                
            posteriors[c] = log_posterior
            
        # Select target class key that maximized posterior log value
        return max(posteriors, key=posteriors.get)

# --- EXECUTION VERIFICATION ---
print("\n" + "=" * 60)
print("PROJECT 2: TESTING NAIVE BAYES CLASSIFIER")
print("=" * 60)

# Mock Training Dataset (Features: [Daily App Clicks, Active Support Tickets])
X_train = np.array([
    [95, 0], [120, 1], [88, 0],   # Class 1: Retained Customers
    [5, 4],  [12, 6],  [3, 3]      # Class 0: Churned Customers
])
y_train = np.array([1, 1, 1, 0, 0, 0])

# Initialize and train our model
clf = GaussianNaiveBayesFromScratch()
clf.fit(X_train, y_train)

# Test on completely new profiles
X_new = np.array([
    [100, 0],  # Active user, zero complaints
    [8, 5]     # Low activity user, high complaints
])
predictions = clf.predict(X_new)

print("Evaluated Test Profiles:\n", X_new)
print("Model Predictions (Class Labels):", predictions)
print("=" * 60)