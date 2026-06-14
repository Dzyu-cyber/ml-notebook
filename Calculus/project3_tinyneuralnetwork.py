# ============================================================
# PROJECT 3: MULTI-LAYER NEURAL NETWORK WITH MANUAL BACKPROP
# ============================================================
import numpy as np

print("\n" + "=" * 70)
print("PROJECT 3: FULLY MANUAL NEURAL NETWORK ENGINE")
print("=" * 70)

class ComputationalGraphNeuralNetwork:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.1):
        np.random.seed(1)  # Fix seed inside class scope for validation predictability
        self.lr = lr
        
        # Initialize internal transformation matrices randomly
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.1
        self.b2 = np.zeros((1, output_dim))
        
    def _sigmoid(self, matrix_z):
        # Forward structural activation equation
        return 1.0 / (1.0 + np.exp(-matrix_z))
    
    def _sigmoid_derivative(self, cached_activation_a):
        # Calculus derivative expressed directly in terms of output cached state
        return cached_activation_a * (1.0 - cached_activation_a)
        
    def forward_pass(self, X_batch):
        """ Sequentially moves input metrics forward through the computational graph """
        # Step 1: Input to Hidden layer linear transformation
        self.z1 = np.dot(X_batch, self.W1) + self.b1
        # Step 2: Apply non-linear hidden activation function
        self.a1 = self._sigmoid(self.z1)
        
        # Step 3: Hidden to Output layer linear transformation
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        # Step 4: Final output activation function prediction
        self.a2 = self._sigmoid(self.z2)
        
        return self.a2

    def backward_pass(self, X_batch, y_true_batch, y_predicted_batch):
        """ Appends localized chain rule multiplication steps backwards from the loss node """
        num_records = X_batch.shape[0]
        
        # Step A: Compute localized derivative at output layer node
        # Loss = Mean Squared Error = (1/N) * sum((y_pred - y_true)^2)
        # dLoss/dy_pred = 2 * (y_pred - y_true) / N
        d_a2 = 2 * (y_predicted_batch - y_true_batch) / num_records
        
        # Multiply by local activation derivative node via Chain Rule
        # dz2 = dLoss/dy_pred * dy_pred/dz2
        d_z2 = d_a2 * self._sigmoid_derivative(y_predicted_batch)
        
        # Step B: Determine necessary adjustment steps for Layer 2 parameters
        # dLoss/dW2 = a1^T * dz2
        d_W2 = np.dot(self.a1.T, d_z2)
        d_b2 = np.sum(d_z2, axis=0, keepdims=True)
        
        # Step C: Propagate gradient chain back across hidden layer boundary
        # da1 = dz2 * W2^T
        d_a1 = np.dot(d_z2, self.W2.T)
        # dz1 = da1 * sigmoid_derivative(a1)
        d_z1 = d_a1 * self._sigmoid_derivative(self.a1)
        
        # Step D: Determine necessary adjustment steps for Layer 1 parameters
        d_W1 = np.dot(X_batch.T, d_z1)
        d_b1 = np.sum(d_z1, axis=0, keepdims=True)
        
        # Step E: Apply explicit Gradient Descent adjustments
        self.W2 -= self.lr * d_W2
        self.b2 -= self.lr * d_b2
        self.W1 -= self.lr * d_W1
        self.b1 -= self.lr * d_b1

# --- TESTING PIPELINE EXECUTION ---

# Multi-label task inputs (3 features, 4 separate sample instances)
X_data = np.array([
    [0, 0, 1],
    [1, 1, 1],
    [1, 0, 1],
    [0, 1, 1]
])
# Ground truth objective matches
y_truth = np.array([[0.1], [0.9], [0.9], [0.1]])

# Create a network instance: 3 inputs -> 4 hidden neurons -> 1 output prediction neuron
nn = ComputationalGraphNeuralNetwork(input_dim=3, hidden_dim=4, output_dim=1, lr=0.6)

print("Starting network optimization training loop...")
for generation in range(3000):
    predictions = nn.forward_pass(X_data)
    nn.backward_pass(X_data, y_truth, predictions)
    
    if (generation + 1) % 1000 == 0:
        epoch_mse = np.mean((predictions - y_truth) ** 2)
        print(f"Training Generations: {generation+1:4d} | Current Batch MSE Loss: {epoch_mse:.6f}")

print("-" * 50)
print("Final Evaluation Predictions vs Reality:")
final_predictions = nn.forward_pass(X_data)
for item_idx in range(len(y_truth)):
    print(f"Target Objective: {y_truth[item_idx][0]} | Network Prediction: {final_predictions[item_idx][0]:.4f}")
print("=" * 70)