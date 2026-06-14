# =============================================================================
# PHASE C — NEURAL NETWORKS + MNIST CLASSIFIER
# PHASE D — FULL TRAINING PIPELINE
# =============================================================================
#
# PHASE C — Neural Networks
#   - nn.Module (how to define any network)
#   - Layers (Linear, BatchNorm, Dropout)
#   - Activation functions (ReLU, GELU, Sigmoid, Softmax)
#   - Loss functions (MSE, CrossEntropy, BCE)
#   - Optimizers (SGD, Adam, with schedulers)
#   - Build: MNIST digit classifier (MLP)
#
# PHASE D — Training Pipelines
#   - Dataset (custom + built-in)
#   - DataLoader (batching, shuffling, workers)
#   - Train loop (forward, loss, backward, step)
#   - Validation loop (no grad, metrics)
#   - Saving and loading models
#   - Build: Full production-ready training pipeline
#
# KEY INSIGHT:
#   Every neural network in PyTorch follows the same 3-step pattern:
#     1. Define: class MyNet(nn.Module) → __init__ + forward
#     2. Train:  forward → loss → backward → step → zero_grad
#     3. Eval:   with torch.no_grad(): forward → metrics
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def section(title):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)

def subsection(title):
    print(f"\n  --- {title} ---")


# =============================================================================
# SECTION 1 — nn.Module: THE BASE CLASS FOR EVERYTHING
# =============================================================================
#
# THEORY:
# nn.Module is PyTorch's base class for ALL neural networks and layers.
# To build any network, you:
#   1. Subclass nn.Module
#   2. Define __init__: register all layers as attributes
#   3. Define forward: describe the forward pass computation
#
# When you do model.parameters(), PyTorch recursively finds all
# nn.Module children and their parameters — this is how .to(device)
# and optimizer(model.parameters()) work.
#
# REGISTERED vs UNREGISTERED:
#   Use self.layer = nn.Linear(...)   → registered (appears in parameters())
#   Use self.temp  = torch.randn(...) → NOT registered (just a regular attr)
#   Use self.register_buffer(...)     → registered but NOT a parameter (e.g. BN stats)

section("SECTION 1 — nn.Module: The Base Class")

# Minimal custom module
class MyLinear(nn.Module):
    """
    Manual implementation of a Linear layer from scratch.
    This shows exactly what nn.Linear does internally.
    W: (out_features, in_features)
    b: (out_features,)
    output = input @ W.T + b
    """
    def __init__(self, in_features, out_features):
        super().__init__()   # MUST call parent __init__ first!
        # nn.Parameter wraps a tensor and registers it as a model parameter
        # Autograd always tracks nn.Parameter (requires_grad=True by default)
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # x: (batch, in_features) → output: (batch, out_features)
        return x @ self.weight.T + self.bias

    def __repr__(self):
        return f"MyLinear(in={self.weight.shape[1]}, out={self.weight.shape[0]})"

layer = MyLinear(4, 3)
x_test = torch.randn(5, 4)   # batch=5, features=4
out = layer(x_test)

print(f"\n  MyLinear(4, 3):")
print(f"  Input shape : {x_test.shape}")
print(f"  Output shape: {out.shape}")
print(f"  Parameters  : {sum(p.numel() for p in layer.parameters())} total")
print(f"  Weight shape: {layer.weight.shape}")
print(f"  Bias shape  : {layer.bias.shape}")

# Explore model attributes
print(f"\n  model.parameters() iterates:")
for name, p in layer.named_parameters():
    print(f"    {name}: shape={p.shape}, requires_grad={p.requires_grad}")


# =============================================================================
# SECTION 2 — COMMON LAYERS
# =============================================================================
#
# THEORY:
# PyTorch provides all standard layers in torch.nn.
# Understanding the shapes is critical:
#
# nn.Linear(in_features, out_features)
#   Input:  (*, in_features)  — any number of leading dims
#   Output: (*, out_features)
#   Weight: (out_features, in_features)
#   Bias:   (out_features,)
#   Operation: output = input @ weight.T + bias
#
# nn.BatchNorm1d(num_features)
#   Normalizes each FEATURE across the batch.
#   Input:  (B, C) or (B, C, L)
#   Learns: gamma (scale) and beta (shift) per feature
#   During training: uses batch mean/std
#   During eval: uses running mean/std (accumulated during training)
#   CRITICAL: call model.train() / model.eval() to switch modes!
#
# nn.Dropout(p=0.5)
#   During training: randomly zeros p fraction of units
#   During eval: passes all units unchanged (scales by (1-p) implicitly)
#   Purpose: regularization — prevents co-adaptation of neurons
#
# nn.Embedding(num_embeddings, embedding_dim)
#   Learnable lookup table: maps integer indices → dense vectors
#   Input:  (B, T) — integers in [0, num_embeddings)
#   Output: (B, T, embedding_dim)
#   Used for: words, tokens, categorical features

section("SECTION 2 — Common Layers")

subsection("nn.Linear")
linear = nn.Linear(4, 8)   # 4 inputs → 8 outputs
x = torch.randn(32, 4)     # batch=32, features=4
out = linear(x)
print(f"\n  nn.Linear(4, 8):")
print(f"  Input: {x.shape} → Output: {out.shape}")
print(f"  Weight: {linear.weight.shape}, Bias: {linear.bias.shape}")
print(f"  Params: {sum(p.numel() for p in linear.parameters())}")

subsection("nn.BatchNorm1d")
# THEORY: BN normalizes activations to have mean≈0, std≈1
# Why? Gradients flow better when activations aren't wildly scaled.
# Without BN: deep networks suffer from internal covariate shift.
# With BN: you can use higher learning rates and train much deeper.
bn = nn.BatchNorm1d(8)    # normalize 8 features
bn.train()                 # must be in train mode for batch statistics
out_bn = bn(out)
print(f"\n  nn.BatchNorm1d(8):")
print(f"  Input mean: {out.mean():.4f}, std: {out.std():.4f}")
print(f"  After BN mean: {out_bn.mean():.4f}, std: {out_bn.std():.4f}")
print(f"  Learnable: gamma={bn.weight.shape}, beta={bn.bias.shape}")

subsection("nn.Dropout")
dropout = nn.Dropout(p=0.5)
dropout.train()
x_drop = torch.ones(2, 6)
out_drop = dropout(x_drop)
print(f"\n  nn.Dropout(p=0.5) in training mode:")
print(f"  Input:  {x_drop}")
print(f"  Output: {out_drop}")
print(f"  (Zeros ~50% of values, scales survivors by 1/(1-p)=2 to keep expected value)")

dropout.eval()
out_drop_eval = dropout(x_drop)
print(f"  In eval mode: {out_drop_eval}  (no dropout, all 1.0)")

subsection("nn.Embedding")
vocab_size, embed_dim = 10, 4
emb = nn.Embedding(vocab_size, embed_dim)
token_ids = torch.tensor([[1, 5, 3], [0, 2, 9]])  # (B=2, T=3) integer ids
embedded = emb(token_ids)                           # → (2, 3, 4)
print(f"\n  nn.Embedding(vocab=10, dim=4):")
print(f"  Token IDs shape: {token_ids.shape}")
print(f"  Embedded shape: {embedded.shape}  (B=2, T=3, D=4)")
print(f"  Each token gets a dense vector learned during training")


# =============================================================================
# SECTION 3 — ACTIVATION FUNCTIONS
# =============================================================================
#
# THEORY:
# Without activation functions, any depth of linear layers collapses to a
# single linear layer (W_n @ W_{n-1} @ ... @ W_1 = W_combined).
# Non-linear activations allow the network to learn complex mappings.
#
# RELU(x) = max(0, x)
#   - Default choice for hidden layers
#   - No vanishing gradient for x > 0
#   - Dead neurons problem: x < 0 → gradient = 0 forever
#   - Fast to compute
#
# GELU(x) = x * Φ(x)  (Gaussian Error Linear Unit)
#   - Used in Transformers (BERT, GPT)
#   - Smoother than ReLU
#
# SIGMOID(x) = 1/(1+e^{-x})
#   - Output in (0,1) → use for binary classification OUTPUT layer
#   - DO NOT use in hidden layers (vanishing gradient!)
#
# TANH(x) = (e^x - e^{-x}) / (e^x + e^{-x})
#   - Output in (-1,1) → zero-centered (better than sigmoid for hidden)
#   - Still has vanishing gradient for |x| >> 0
#
# SOFTMAX(x_i) = e^{x_i} / Σ e^{x_j}
#   - Output is a probability distribution (sums to 1)
#   - Use for multi-class classification OUTPUT layer
#   - nn.CrossEntropyLoss already applies log_softmax internally!

section("SECTION 3 — Activation Functions")

x_act = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
print(f"\n  Input: {x_act.numpy()}")
print(f"\n  {'Activation':>12} | {'Output'}")
print(f"  {'-'*55}")
print(f"  {'ReLU':>12} : {torch.relu(x_act).numpy()}")
print(f"  {'GELU':>12} : {torch.nn.functional.gelu(x_act).numpy().round(3)}")
print(f"  {'Sigmoid':>12} : {torch.sigmoid(x_act).numpy().round(3)}")
print(f"  {'Tanh':>12} : {torch.tanh(x_act).numpy().round(3)}")
print(f"  {'LeakyReLU':>12} : {torch.nn.functional.leaky_relu(x_act, 0.1).numpy()}")

x_logits = torch.tensor([1.0, 2.0, 0.5, -1.0])
print(f"\n  Softmax({x_logits.numpy()}) = {torch.softmax(x_logits, dim=0).numpy().round(3)}")
print(f"  Sums to: {torch.softmax(x_logits, dim=0).sum():.4f}")

# Module form (use in nn.Sequential or forward())
print(f"\n  Module-form activations (use in Sequential):")
print(f"  nn.ReLU(), nn.GELU(), nn.Sigmoid(), nn.Tanh(), nn.Softmax(dim=-1)")


# =============================================================================
# SECTION 4 — LOSS FUNCTIONS
# =============================================================================
#
# THEORY:
# Loss = how wrong the model's predictions are.
# Choosing the right loss is CRITICAL — it defines what you're optimizing.
#
# nn.MSELoss()     → regression (predicting a continuous value)
#   Loss = (1/N) Σ (y_pred - y_true)²
#
# nn.BCELoss()     → binary classification (after sigmoid)
#   Loss = -(1/N) Σ [y*log(ŷ) + (1-y)*log(1-ŷ)]
#
# nn.BCEWithLogitsLoss()  → binary classification (no sigmoid needed)
#   Numerically more stable (combines sigmoid + BCE internally)
#   PREFER this over separate sigmoid + BCELoss
#
# nn.CrossEntropyLoss()   → multi-class classification
#   Takes RAW LOGITS (NOT softmax output!)
#   Internally: applies log_softmax + NLLLoss
#   CRITICAL: labels must be torch.long (int64)!
#   Loss = -(1/N) Σ log(ŷ[y_true])

section("SECTION 4 — Loss Functions")

# MSE Loss
mse = nn.MSELoss()
y_pred_mse = torch.tensor([2.5, 3.1, 1.8])
y_true_mse = torch.tensor([2.0, 3.0, 2.0])
print(f"\n  MSELoss:")
print(f"  y_pred = {y_pred_mse.numpy()}")
print(f"  y_true = {y_true_mse.numpy()}")
print(f"  Loss   = {mse(y_pred_mse, y_true_mse):.4f}")
print(f"  Manual = {((y_pred_mse - y_true_mse)**2).mean():.4f}")

# BCEWithLogitsLoss (binary classification)
bce = nn.BCEWithLogitsLoss()
logits_bce = torch.tensor([2.0, -1.0, 0.5, -3.0])   # raw logits (no sigmoid!)
labels_bce = torch.tensor([1.0, 0.0, 1.0, 0.0])      # must be float!
print(f"\n  BCEWithLogitsLoss (recommended for binary classification):")
print(f"  Logits   = {logits_bce.numpy()}")
print(f"  Probs    = {torch.sigmoid(logits_bce).numpy().round(3)}")
print(f"  Labels   = {labels_bce.numpy()}")
print(f"  Loss     = {bce(logits_bce, labels_bce):.4f}")

# CrossEntropyLoss (multi-class)
ce = nn.CrossEntropyLoss()
logits_ce = torch.tensor([[2.0, 0.5, -1.0],   # batch sample 1: logits for 3 classes
                            [0.1, 3.0,  0.5],  # batch sample 2
                            [-1.0, 0.5, 2.5]]) # batch sample 3
labels_ce = torch.tensor([0, 1, 2], dtype=torch.long)  # TRUE class indices
print(f"\n  CrossEntropyLoss (multi-class):")
print(f"  Logits (3 samples, 3 classes):\n{logits_ce}")
print(f"  Labels (int64!): {labels_ce.numpy()}")
print(f"  Loss   = {ce(logits_ce, labels_ce):.4f}")
print(f"  Predicted classes: {logits_ce.argmax(dim=1).numpy()}")
print(f"  Correct: {(logits_ce.argmax(dim=1) == labels_ce).sum().item()} / {len(labels_ce)}")


# =============================================================================
# SECTION 5 — OPTIMIZERS AND LR SCHEDULERS
# =============================================================================
#
# THEORY:
# Optimizer = how to UPDATE parameters given their gradients.
# All optimizers follow: θ ← θ - optimizer.step(∇L)
#
# SGD: θ ← θ - lr * grad
#   Pros: simple, sometimes generalizes better
#   Cons: sensitive to lr, needs momentum for stability
#
# Adam: adaptive learning rate per parameter (recall from NumPy project!)
#   Pros: works well with default lr=0.001, robust
#   Cons: can overfit, worse generalization in some settings
#
# LEARNING RATE SCHEDULERS:
#   Adjusts lr during training (reduces lr as training progresses).
#   StepLR:         reduce by gamma every step_size epochs
#   CosineAnnealing: smoothly decay lr following a cosine curve
#   ReduceLROnPlateau: reduce when validation loss stops improving

section("SECTION 5 — Optimizers and LR Schedulers")

# Create a simple model to demonstrate optimizers
model_demo = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))

# SGD
sgd = optim.SGD(model_demo.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
# weight_decay=1e-4 adds L2 regularization (same as lambda_=0.0001)

# Adam
adam = optim.Adam(model_demo.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
# betas: (β1, β2) — momentum coefficients for 1st and 2nd moments

# AdamW (Adam with proper weight decay — preferred in practice!)
adamw = optim.AdamW(model_demo.parameters(), lr=1e-3, weight_decay=0.01)

print(f"\n  Optimizer summary:")
print(f"  SGD:   lr=0.01, momentum=0.9, weight_decay=1e-4")
print(f"  Adam:  lr=1e-3, betas=(0.9, 0.999)")
print(f"  AdamW: lr=1e-3, weight_decay=0.01 (preferred for Transformers)")

# LR Schedulers
scheduler_step = optim.lr_scheduler.StepLR(adam, step_size=10, gamma=0.5)
scheduler_cos  = optim.lr_scheduler.CosineAnnealingLR(adam, T_max=50)
scheduler_plat = optim.lr_scheduler.ReduceLROnPlateau(adam, mode='min', patience=5)

print(f"\n  LR schedule over 30 epochs (StepLR: halve every 10 epochs):")
adam_demo = optim.Adam(model_demo.parameters(), lr=0.01)
scheduler_demo = optim.lr_scheduler.StepLR(adam_demo, step_size=10, gamma=0.5)
print(f"  {'Epoch':>6} | {'LR':>10}")
print(f"  {'-'*20}")
for ep in range(30):
    scheduler_demo.step()
    if ep % 5 == 0:
        print(f"  {ep:>6} | {scheduler_demo.get_last_lr()[0]:>10.6f}")


# =============================================================================
# SECTION 6 — BUILD A NEURAL NETWORK (MLP)
# =============================================================================
#
# THEORY:
# Multi-Layer Perceptron (MLP) = stack of Linear + Activation layers.
# For MNIST:
#   Input: 28×28 = 784 pixels (flattened)
#   Hidden layers: several (e.g., 784 → 512 → 256 → 128)
#   Output: 10 units = 10 digit classes (0-9)
#   Activation: ReLU in hidden layers
#   Output activation: none (CrossEntropyLoss applies softmax internally)

section("SECTION 6 — Build an MLP")

class MLP(nn.Module):
    """
    Multi-Layer Perceptron for MNIST digit classification.
    Architecture: 784 → 512 → 256 → 128 → 10

    Key design decisions:
    - ReLU activations (not sigmoid) — avoids vanishing gradients
    - BatchNorm after each linear layer — stable training
    - Dropout for regularization — prevents overfitting
    - No activation at output — CrossEntropyLoss handles it
    """
    def __init__(self, input_dim=784, hidden_dims=[512, 256, 128], num_classes=10, dropout_p=0.3):
        super().__init__()

        # Build layers dynamically
        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_p)
            ]
            in_dim = hidden_dim

        # Output layer (no activation — CrossEntropyLoss expects raw logits)
        layers.append(nn.Linear(in_dim, num_classes))

        # nn.Sequential chains layers in order
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, 28, 28) or (B, 784)
        # Flatten everything except batch dim
        x = x.view(x.shape[0], -1)   # (B, 784)
        return self.network(x)         # (B, 10)

# Instantiate and inspect
model = MLP(input_dim=784, hidden_dims=[512, 256, 128], num_classes=10).to(device)

print(f"\n  MLP Architecture:")
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n  Total parameters    : {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")

# Verify forward pass shapes
dummy_input = torch.randn(16, 1, 28, 28).to(device)   # batch of 16 MNIST images
dummy_output = model(dummy_input)
print(f"\n  Dummy forward pass: {dummy_input.shape} → {dummy_output.shape}")


# =============================================================================
# SECTION 7 — DATASET AND DATALOADER (PHASE D)
# =============================================================================
#
# THEORY:
# Dataset: Wraps your data. Knows how to:
#   - Tell its length: __len__()
#   - Return one sample: __getitem__(idx)
#
# DataLoader: Wraps a Dataset to:
#   - Batch samples together
#   - Shuffle data each epoch
#   - Load data in parallel (num_workers > 0)
#
# Why DataLoader?
#   - Your dataset might be larger than RAM (lazy loading)
#   - Batching manually is tedious and error-prone
#   - Shuffling prevents the model from memorizing data order
#
# In production: Dataset fetches data from disk, applies transforms,
# and DataLoader assembles it into batches.

section("SECTION 7 — Dataset and DataLoader (Phase D)")

class SyntheticMNIST(Dataset):
    """
    Synthetic MNIST-like dataset.
    In reality you'd use: torchvision.datasets.MNIST
    We create synthetic data with the EXACT same format.

    Format:
      images: (N, 1, 28, 28) float32 in [0, 1]
      labels: (N,) int64 in [0, 9]
    """
    def __init__(self, n_samples=1000, seed=42):
        torch.manual_seed(seed)
        # Simulate MNIST-like normalized images
        self.images = torch.rand(n_samples, 1, 28, 28)   # (N, C, H, W)
        self.labels = torch.randint(0, 10, (n_samples,), dtype=torch.long)
        self.n = n_samples

    def __len__(self):
        return self.n   # DataLoader calls this to know the dataset size

    def __getitem__(self, idx):
        # Return ONE sample. DataLoader stacks many __getitem__ calls into a batch.
        return self.images[idx], self.labels[idx]   # (1,28,28), scalar

# Create dataset
full_dataset = SyntheticMNIST(n_samples=1000)
print(f"\n  Dataset:")
print(f"  Total samples: {len(full_dataset)}")
print(f"  Sample 0 shape: {full_dataset[0][0].shape}, label: {full_dataset[0][1].item()}")

# Train/val split (80/20)
train_size = int(0.8 * len(full_dataset))
val_size   = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
print(f"\n  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

# DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,           # MUST shuffle training data each epoch
    num_workers=0,          # 0 = no multiprocessing (increase for large datasets)
    pin_memory=False,       # True speeds up CPU→GPU transfer (set True if using GPU)
    drop_last=False         # keep last incomplete batch
)
val_loader = DataLoader(
    val_dataset,
    batch_size=128,         # can use larger batches for validation (no gradient)
    shuffle=False,          # DON'T shuffle validation (want consistent metrics)
    num_workers=0
)

print(f"\n  DataLoader:")
print(f"  Train batches: {len(train_loader)}  ({train_size} / 64 = {len(train_loader)})")
print(f"  Val batches  : {len(val_loader)}")

# Inspect one batch
X_batch, y_batch = next(iter(train_loader))
print(f"\n  One batch: X={X_batch.shape}, y={y_batch.shape}, dtype: {X_batch.dtype}/{y_batch.dtype}")


# =============================================================================
# SECTION 8 — FULL TRAINING PIPELINE (PHASE D)
# =============================================================================
#
# THEORY:
# THE TRAINING LOOP — every neural network follows this exact structure:
#
# FOR each epoch:
#   model.train()                    ← enable BatchNorm/Dropout training mode
#   FOR each batch in train_loader:
#     optimizer.zero_grad()          ← clear gradients from previous batch
#     outputs = model(inputs)        ← forward pass
#     loss = criterion(outputs, labels) ← compute loss
#     loss.backward()                ← compute gradients (backprop)
#     optimizer.step()               ← update parameters
#   model.eval()                     ← disable Dropout, use running BN stats
#   WITH torch.no_grad():
#     FOR each batch in val_loader:
#       compute validation metrics
#   scheduler.step()                 ← update learning rate
#
# CRITICAL ORDER:
#   1. zero_grad BEFORE forward (or before backward)
#   2. backward AFTER loss computation
#   3. step AFTER backward
#   4. Never mix train/eval modes

section("SECTION 8 — Full Training Pipeline")

# Helper functions
def compute_accuracy(logits, labels):
    """Accuracy: fraction of correct predictions."""
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full training epoch. Returns avg loss and accuracy."""
    model.train()   # ← enable BatchNorm training mode, enable Dropout
    total_loss, total_acc = 0.0, 0.0

    for batch_idx, (inputs, labels) in enumerate(loader):
        # Move to device
        inputs  = inputs.to(device)
        labels  = labels.to(device)

        # 1. Zero gradients (accumulation bug prevention!)
        optimizer.zero_grad()

        # 2. Forward pass
        outputs = model(inputs)               # (B, 10) raw logits

        # 3. Compute loss
        loss = criterion(outputs, labels)     # CrossEntropyLoss(logits, targets)

        # 4. Backward pass
        loss.backward()                       # compute gradients

        # 5. (Optional) Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 6. Update parameters
        optimizer.step()                      # W ← W - lr * grad

        # Track metrics (detach from graph!)
        total_loss += loss.item()             # .item() → Python float, no grad
        total_acc  += compute_accuracy(outputs.detach(), labels)

    avg_loss = total_loss / len(loader)
    avg_acc  = total_acc  / len(loader)
    return avg_loss, avg_acc

@torch.no_grad()   # decorator disables grad for entire function
def validate(model, loader, criterion, device):
    """Run validation. Returns avg loss and accuracy."""
    model.eval()   # ← disable Dropout, use running BN stats

    total_loss, total_acc = 0.0, 0.0
    all_preds, all_labels = [], []

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss    = criterion(outputs, labels)

        total_loss += loss.item()
        total_acc  += compute_accuracy(outputs, labels)

        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    avg_loss = total_loss / len(loader)
    avg_acc  = total_acc  / len(loader)
    return avg_loss, avg_acc, all_preds, all_labels

# =============================================================================
# SECTION 9 — TRAINING THE MNIST MLP
# =============================================================================

section("SECTION 9 — Training MNIST MLP")

# Re-initialize model
model = MLP(input_dim=784, hidden_dims=[256, 128], num_classes=10, dropout_p=0.3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

N_EPOCHS = 20
best_val_acc = 0.0
best_model_state = None
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print(f"\n  Training MNIST MLP — {N_EPOCHS} epochs:")
print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")
print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>9} | {'LR':>10}")
print(f"  {'-'*70}")

for epoch in range(N_EPOCHS):
    # Training
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)

    # Validation
    v_loss, v_acc, v_preds, v_labels = validate(model, val_loader, criterion, device)

    # LR scheduler step
    scheduler.step()

    # Track history
    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['val_loss'].append(v_loss)
    history['val_acc'].append(v_acc)

    # Save best model
    if v_acc > best_val_acc:
        best_val_acc = v_acc
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    curr_lr = scheduler.get_last_lr()[0]
    if epoch % 2 == 0 or epoch == N_EPOCHS - 1:
        print(f"  {epoch:>6} | {tr_loss:>11.4f} | {tr_acc:>9.4f} | {v_loss:>10.4f} | {v_acc:>9.4f} | {curr_lr:>10.6f}")

print(f"\n  Best Validation Accuracy: {best_val_acc:.4f}")


# =============================================================================
# SECTION 10 — SAVING AND LOADING MODELS (PHASE D)
# =============================================================================
#
# THEORY:
# Two ways to save models:
#
# 1. Save state_dict (RECOMMENDED):
#    - Saves only parameters (weights + biases), not the architecture
#    - Smaller file, more flexible
#    - Must recreate the model class to load
#    - torch.save(model.state_dict(), 'model.pth')
#    - model.load_state_dict(torch.load('model.pth'))
#
# 2. Save entire model (AVOID for production):
#    - Saves architecture + parameters
#    - Larger file, tied to your class definitions
#    - torch.save(model, 'model.pth')
#    - model = torch.load('model.pth')
#
# CHECKPOINT: also save optimizer state + epoch for resuming training
#   Useful for long training runs (resume after interruption)

section("SECTION 10 — Saving and Loading Models")

# Save state_dict
save_path = '/tmp/mnist_mlp.pth'
torch.save(model.state_dict(), save_path)
print(f"\n  ✅ Saved model.state_dict() to {save_path}")

# Load state_dict
model_loaded = MLP(input_dim=784, hidden_dims=[256, 128], num_classes=10).to(device)
model_loaded.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
model_loaded.eval()
print(f"  ✅ Loaded state_dict into new model instance")

# Verify loaded model gives same predictions
dummy = torch.randn(4, 1, 28, 28).to(device)
with torch.no_grad():
    out_original = model(dummy)
    out_loaded   = model_loaded(dummy)
print(f"  Predictions match: {torch.allclose(out_original, out_loaded)}")

# Full checkpoint (for resuming training)
checkpoint = {
    'epoch'          : N_EPOCHS,
    'model_state'    : model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'scheduler_state': scheduler.state_dict(),
    'best_val_acc'   : best_val_acc,
    'history'        : history,
}
torch.save(checkpoint, '/tmp/mnist_checkpoint.pth')
print(f"  ✅ Saved full checkpoint with epoch, optimizer, scheduler, history")

# Load checkpoint (resume training)
ckpt = torch.load('/tmp/mnist_checkpoint.pth', map_location=device, weights_only=False)
model_resume = MLP(input_dim=784, hidden_dims=[256, 128], num_classes=10).to(device)
model_resume.load_state_dict(ckpt['model_state'])
print(f"  ✅ Resumed from epoch {ckpt['epoch']}, best_val_acc={ckpt['best_val_acc']:.4f}")


# =============================================================================
# SECTION 11 — EVALUATION METRICS
# =============================================================================
#
# THEORY:
# Beyond accuracy — especially important for imbalanced datasets.

section("SECTION 11 — Evaluation Metrics")

# Confusion matrix
def confusion_matrix(preds, labels, num_classes=10):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for p, t in zip(preds, labels):
        cm[t, p] += 1
    return cm

cm = confusion_matrix(v_preds, v_labels)
print(f"\n  Confusion Matrix (10×10):")
print(cm)

# Per-class accuracy
print(f"\n  Per-class accuracy:")
for cls in range(10):
    total = v_labels.eq(cls).sum().item()
    if total > 0:
        correct = cm[cls, cls].item()
        print(f"    Class {cls}: {correct}/{total} = {correct/total*100:.1f}%")

# Training history summary
print(f"\n  Training History:")
print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>10} | {'Val Acc':>9}")
print(f"  {'-'*45}")
for i in [0, 4, 9, 14, 19]:
    print(f"  {i:>6} | {history['train_loss'][i]:>11.4f} | "
          f"{history['val_loss'][i]:>10.4f} | {history['val_acc'][i]:>9.4f}")

print(f"\n  Early stopping would have stopped at epoch "
      f"{history['val_acc'].index(max(history['val_acc']))}")


# =============================================================================
# SECTION 12 — COMMON BUGS AND FIXES
# =============================================================================

section("SECTION 12 — Common PyTorch Bugs and Fixes")

print(f"""
  BUG 1: Forgot to zero gradients
  ─────────────────────────────────────────────────────────────
  SYMPTOM: Loss explodes or oscillates wildly
  BAD:  loss.backward(); optimizer.step()
  GOOD: optimizer.zero_grad(); loss.backward(); optimizer.step()

  BUG 2: Wrong label dtype for CrossEntropyLoss
  ─────────────────────────────────────────────────────────────
  SYMPTOM: RuntimeError: expected scalar type Long
  BAD:  labels = torch.tensor([0, 1, 2])           # int32
  GOOD: labels = torch.tensor([0, 1, 2], dtype=torch.long)

  BUG 3: Applied softmax before CrossEntropyLoss
  ─────────────────────────────────────────────────────────────
  SYMPTOM: Loss doesn't decrease (double softmax — values near uniform)
  BAD:  loss = criterion(torch.softmax(logits, dim=1), labels)
  GOOD: loss = criterion(logits, labels)  # CE applies log_softmax internally!

  BUG 4: Forgot model.train() / model.eval()
  ─────────────────────────────────────────────────────────────
  SYMPTOM: Validation accuracy oddly lower than expected
  BAD:  for inputs, labels in val_loader:  # dropout still active!
  GOOD: model.eval(); for inputs, labels in val_loader:

  BUG 5: Tensors on different devices
  ─────────────────────────────────────────────────────────────
  SYMPTOM: RuntimeError: Expected all tensors to be on the same device
  BAD:  loss = criterion(model(X_cpu), y_gpu)
  GOOD: X_gpu = X_cpu.to(device); loss = criterion(model(X_gpu), y_gpu)

  BUG 6: Calling .numpy() on a CUDA tensor
  ─────────────────────────────────────────────────────────────
  SYMPTOM: RuntimeError: Can't call numpy() on Tensor on GPU
  BAD:  arr = tensor.numpy()
  GOOD: arr = tensor.cpu().numpy()
  GOOD: arr = tensor.detach().cpu().numpy()  # if requires_grad=True
""")

section("PHASE C + D COMPLETE")
print("""
  Phase C — Neural Networks DONE:
    ✅ nn.Module (subclass, __init__, forward)
    ✅ Layers (Linear, BatchNorm, Dropout, Embedding)
    ✅ Activations (ReLU, GELU, Sigmoid, Tanh, Softmax)
    ✅ Loss functions (MSE, BCEWithLogits, CrossEntropy)
    ✅ Optimizers (SGD, Adam, AdamW + weight decay)
    ✅ LR schedulers (StepLR, CosineAnnealing, ReduceLROnPlateau)
    ✅ Built MLP for MNIST (784 → 512 → 256 → 128 → 10)

  Phase D — Training Pipeline DONE:
    ✅ Dataset (__len__, __getitem__)
    ✅ DataLoader (batch, shuffle, workers)
    ✅ Train loop (zero_grad → forward → loss → backward → step)
    ✅ Validation loop (@torch.no_grad, model.eval())
    ✅ Saving/loading state_dict and full checkpoints
    ✅ Evaluation metrics (confusion matrix, per-class accuracy)
    ✅ Common bugs and fixes

  NEXT: Phase E — CNNs (Convolution, Pooling, Feature Maps, Image Classifier)
""")
