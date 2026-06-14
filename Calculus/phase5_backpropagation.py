# ============================================================
# PHASE 5: TINY NEURAL NETWORK WITH MANUAL BACKPROPAGATION
# ============================================================
import numpy as np

# Set random seed for consistency
np.random.seed(42)

print("=" * 60)
# Network Architecture: 2 Inputs -> 2 Hidden Neurons -> 1 Output Neuron
print("INITIALIZING MULTI-LAYER PERCEPTRON ARCHITECTURE")
print("=" * 60)

# Activation Function and its derivative
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_derivative(sigmoid_out):
    # Derivative of sigmoid expressed in terms of its output value
    return sigmoid_out * (1.0 - sigmoid_out)

# Mock Dataset: 4 samples, 2 features (XOR pattern approximation)
X = np.array([
    [0.1, 0.2],
    [0.9, 0.1],
    [0.2, 0.8],
    [0.8, 0.9]
])
y_true = np.array([[0.2], [0.8], [0.8], [0.3]])

# Initialize network weights and biases randomly
W1 = np.random.randn(2, 2)  # Weights for Hidden Layer
b1 = np.zeros((1, 2))       # Bias for Hidden Layer
W2 = np.random.randn(2, 1)  # Weights for Output Layer
b2 = np.zeros((1, 1))       # Bias for Output Layer

learning_rate = 0.5
epochs = 2000

print(f"Initial Target Weights W1:\n{W1}")
print(f"Initial Target Weights W2:\n{W2}")


print("\n" + "=" * 60)
print("RUNNING NETWORK TRAINING PIPELINE")
print("=" * 60)

for epoch in range(epochs):
    # --------------------------------------------------------
    # 1. THE FORWARD PASS
    # --------------------------------------------------------
    # Hidden Layer activation
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)  # Output of Hidden Layer
    
    # Output Layer activation
    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)  # Final Model Predictions (y_pred)
    
    # Calculate Mean Squared Error (MSE) Loss
    loss = np.mean((a2 - y_true) ** 2)
    
    # --------------------------------------------------------
    # 2. THE BACKWARD PASS (MANUAL BACKPROPAGATION)
    # --------------------------------------------------------
    # Step A: Error gradient at the final output layer
    # dLoss/da2 * da2/dz2
    da2 = 2 * (a2 - y_true) / X.shape[0]
    dz2 = da2 * sigmoid_derivative(a2)
    
    # Step B: Gradients for Output Layer parameters (W2, b2)
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)
    
    # Step C: Backpropagate the error to the Hidden Layer
    # dz2/da1 * da1/dz1
    da1 = np.dot(dz2, W2.T)
    dz1 = da1 * sigmoid_derivative(a1)
    
    # Step D: Gradients for Hidden Layer parameters (W1, b1)
    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)
    
    # --------------------------------------------------------
    # 3. PARAMETER UPDATES (GRADIENT DESCENT STEP)
    # --------------------------------------------------------
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    
    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch+1:4d} | Current Batch MSE Loss: {loss:.6f}")

print("\n" + "=" * 60)
print("EVALUATING MODEL PERFORMANCE")
print("=" * 60)
print("True Target Matrix Values:\n", y_true)
print("Final Network Output Predictions:\n", a2)
print("\nConclusion: The manual forward-backward pass backpropagation loop successfully minimized the loss!")
print("=" * 60)