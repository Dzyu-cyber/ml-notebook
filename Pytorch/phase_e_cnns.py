# =============================================================================
# PHASE E — CONVOLUTIONAL NEURAL NETWORKS (CNNs)
# =============================================================================
#
# WHAT YOU'LL LEARN:
#   - Why convolutions instead of fully connected layers for images
#   - How convolution actually works (kernel, stride, padding, dilation)
#   - Pooling layers (Max, Average, Global)
#   - Feature maps and receptive fields
#   - Batch Normalization in CNNs
#   - Classic architectures (LeNet, VGG-style, ResNet)
#   - Residual connections (skip connections) — the key to deep networks
#   - Build: Full image classifier with ResNet-style blocks
#
# THE CORE INSIGHT:
#   Fully connected (MLP) on a 224×224 RGB image:
#     224 × 224 × 3 = 150,528 inputs per image
#     First hidden layer (1024 units): 150,528 × 1024 = 154M parameters
#     Impractical AND overparameterized — won't generalize
#
#   CNN on same image:
#     3×3 kernel, 32 filters: 3 × 3 × 3 × 32 = 864 parameters
#     Learns the SAME filter everywhere (weight sharing)
#     Automatically captures local patterns (edges, textures, shapes)
#     Translation invariant: a cat in top-left = cat in bottom-right
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def section(title):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)

def subsection(title):
    print(f"\n  --- {title} ---")


# =============================================================================
# SECTION 1 — CONVOLUTION: THE THEORY
# =============================================================================
#
# THEORY:
# A convolution slides a small filter (kernel) over the input and computes
# a dot product at each position. This produces a FEATURE MAP.
#
# Key parameters:
#   kernel_size: size of the sliding filter (3×3, 5×5 are most common)
#   in_channels:  C_in  — number of input feature maps
#   out_channels: C_out — number of filters (= number of output feature maps)
#   stride:  how many pixels to skip when sliding (default=1)
#   padding: how many zeros to add around the border (default=0)
#   dilation: spacing between kernel elements (default=1)
#
# Output size formula:
#   H_out = floor((H_in + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1)
#
# Most common: kernel=3, stride=1, padding=1 → H_out = H_in (same size!)
#
# Parameters per Conv2d layer:
#   kernel_size × kernel_size × in_channels × out_channels + out_channels (bias)
#   = k² × C_in × C_out + C_out
#
# Compare with Linear:
#   H_in × W_in × C_in × (H_out × W_out × C_out) — ENORMOUS
#   Conv uses weight SHARING — same filter applied everywhere

section("SECTION 1 — Convolution: Theory and Mechanics")

# Manual convolution to understand what's happening
subsection("Manual 2D Convolution (no PyTorch)")

def manual_conv2d(input_2d, kernel):
    """
    Manually compute 2D convolution (single channel, no padding).
    input_2d: (H, W)  — input feature map
    kernel:   (kH, kW) — convolution filter
    Returns:  (H-kH+1, W-kW+1) output feature map
    """
    H, W = input_2d.shape
    kH, kW = kernel.shape
    H_out = H - kH + 1
    W_out = W - kW + 1

    output = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            # Dot product between kernel and patch at position (i,j)
            patch = input_2d[i:i+kH, j:j+kW]
            output[i, j] = np.sum(patch * kernel)
    return output

# Simple 5x5 input with a vertical edge
image = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
], dtype=float)

# Sobel vertical edge detector
vertical_edge_kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
])

# Sobel horizontal edge detector
horizontal_edge_kernel = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1],
])

output_vert = manual_conv2d(image, vertical_edge_kernel)
output_horiz = manual_conv2d(image, horizontal_edge_kernel)

print(f"\n  Input image (5×5, vertical line in center):")
print(image)
print(f"\n  After VERTICAL edge kernel (detects vertical lines):")
print(output_vert)
print(f"\n  After HORIZONTAL edge kernel (detects horizontal lines):")
print(output_horiz)
print(f"\n  KEY INSIGHT: Convolution with a vertical edge kernel")
print(f"  produces HIGH values at vertical edges → automatic feature detection!")

# Now verify with PyTorch
subsection("PyTorch nn.Conv2d")

# nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=0, bias=False)

# Manually set kernel to vertical edge detector
with torch.no_grad():
    conv.weight[0, 0] = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])

x_img = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, 5, 5)
out_conv = conv(x_img)
print(f"\n  PyTorch Conv2d(1,1,3) with vertical edge kernel:")
print(f"  Input shape:  {x_img.shape}  (B, C_in, H, W)")
print(f"  Output shape: {out_conv.shape}  (B, C_out, H_out, W_out)")
print(f"  Output:\n{out_conv.squeeze().data}")
print(f"  Matches manual: {np.allclose(output_vert, out_conv.squeeze().detach().numpy(), atol=1e-5)}")

subsection("Output Size Formula")
print(f"\n  H_out = floor((H_in + 2*P - D*(K-1) - 1) / S + 1)")
print(f"\n  {'Config':>35} | {'Input':>8} | {'Output'}")
print(f"  {'-'*60}")
configs = [
    (28, 3, 0, 1, 1, "typical: no padding"),
    (28, 3, 1, 1, 1, "padding=1: SAME size!"),
    (28, 3, 0, 2, 1, "stride=2: halves size"),
    (28, 5, 2, 1, 1, "5x5 kernel, same size"),
    (64, 3, 1, 1, 1, "64x64 → still 64x64"),
]
for H, K, P, S, D, desc in configs:
    H_out = int((H + 2*P - D*(K-1) - 1) / S + 1)
    print(f"  K={K},S={S},P={P} ({desc:>22}) | {H:>4}×{H:>3} | {H_out}×{H_out}")

subsection("Parameter Count: Conv vs Linear")
print(f"\n  For a 32×32 RGB input:")
print(f"  {'Layer':>30} | {'Parameters':>15}")
print(f"  {'-'*50}")
cases = [
    ("Linear(32*32*3, 64)", 32*32*3 * 64 + 64),
    ("Conv2d(3, 32, kernel=3)", 3 * 3 * 3 * 32 + 32),
    ("Conv2d(3, 64, kernel=3)", 3 * 3 * 3 * 64 + 64),
    ("Conv2d(32, 64, kernel=3)", 3 * 3 * 32 * 64 + 64),
]
for name, params in cases:
    print(f"  {name:>30} | {params:>15,}")
print(f"\n  Conv2d(3,32,3) has {3*3*3*32+32} params vs Linear {32*32*3*64+64:,} params!")
print(f"  That's a {(32*32*3*64+64) // (3*3*3*32+32)}x reduction in parameters.")


# =============================================================================
# SECTION 2 — POOLING LAYERS
# =============================================================================
#
# THEORY:
# Pooling reduces the spatial dimensions (H, W) of feature maps.
# This does two things:
#   1. Reduces computation (fewer elements to process)
#   2. Increases receptive field (each neuron "sees" more of the input)
#   3. Provides translation invariance (feature present nearby = detected)
#
# MaxPool2d:
#   Takes the MAX value in each window.
#   Preserves the strongest activations (detects "is this feature present?")
#   Most common choice.
#
# AvgPool2d:
#   Takes the AVERAGE value.
#   Smoother, used in some architectures.
#
# GlobalAvgPool:
#   Averages the ENTIRE feature map to a single value per channel.
#   Used at the end of CNNs (replaces the flatten + linear).
#   Result: (B, C, H, W) → (B, C)

section("SECTION 2 — Pooling Layers")

feature_map = torch.tensor([[
    [1.0, 3.0, 2.0, 4.0],
    [5.0, 6.0, 1.0, 2.0],
    [3.0, 1.0, 4.0, 8.0],
    [2.0, 7.0, 5.0, 3.0]
]])  # shape (1, 4, 4) — 1 channel, 4×4 feature map

print(f"\n  Feature map (4×4):\n{feature_map.squeeze()}")

max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

out_max = max_pool(feature_map.unsqueeze(0))
out_avg = avg_pool(feature_map.unsqueeze(0))

print(f"\n  MaxPool2d(2,2) → (2×2):\n{out_max.squeeze()}")
print(f"  AvgPool2d(2,2) → (2×2):\n{out_avg.squeeze()}")

# Global Average Pooling
feature_maps_batch = torch.randn(8, 32, 7, 7)  # (B, C, H, W)
gap = nn.AdaptiveAvgPool2d((1, 1))              # output size (1,1) regardless of input
out_gap = gap(feature_maps_batch)               # (8, 32, 1, 1)
out_gap_flat = out_gap.view(out_gap.shape[0], -1)  # (8, 32)
print(f"\n  Global Avg Pool: {feature_maps_batch.shape} → {out_gap.shape} → {out_gap_flat.shape}")
print(f"  One value per channel, per sample — perfect before final linear layer!")


# =============================================================================
# SECTION 3 — CNN BUILDING BLOCKS
# =============================================================================
#
# THEORY:
# Modern CNNs are built from reusable BLOCKS.
# A standard block = Conv2d → BatchNorm2d → ReLU → (optional Pooling)
#
# BatchNorm2d for images:
#   Normalizes across (B, H, W) for each channel independently.
#   Each channel gets its own gamma and beta.
#   nn.BatchNorm2d(num_features) where num_features = num channels
#
# WHY BN after Conv?
#   After conv, activations can have wildly different scales per channel.
#   BN brings each channel to mean≈0, std≈1 → stable training.

section("SECTION 3 — CNN Building Blocks")

class ConvBlock(nn.Module):
    """
    Standard CNN building block: Conv → BN → ReLU
    This pattern is used EVERYWHERE in modern CNNs.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            # bias=False when using BatchNorm (BN has its own bias term: beta)
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
            # inplace=True: modify tensor in-place (saves memory, slightly faster)
        )

    def forward(self, x):
        return self.block(x)

# Test ConvBlock
block = ConvBlock(3, 32)
x_in = torch.randn(4, 3, 32, 32)   # batch=4, RGB, 32×32
x_out = block(x_in)
print(f"\n  ConvBlock(3, 32): {x_in.shape} → {x_out.shape}")
print(f"  Parameters: {sum(p.numel() for p in block.parameters()):,}")

# Downsampling block (stride=2 halves spatial dimensions)
down_block = ConvBlock(32, 64, stride=2)   # H,W halved!
x_down = down_block(x_out)
print(f"  DownsampleBlock(32,64,stride=2): {x_out.shape} → {x_down.shape}")


# =============================================================================
# SECTION 4 — RESIDUAL CONNECTIONS (THE KEY TO DEEP NETWORKS)
# =============================================================================
#
# THEORY:
# He et al., 2015: "Deep Residual Learning for Image Recognition" (ResNet)
# One of the most cited papers in history (~200k citations).
#
# PROBLEM: As networks get deeper, training gets HARDER.
#   - Gradients vanish through many layers
#   - Optimization landscape becomes more complex
#   - Deeper networks were WORSE than shallower ones
#
# SOLUTION: Residual (Skip) Connections
#   Instead of learning H(x) directly, learn F(x) = H(x) - x (the residual)
#   Output = F(x) + x   ← identity shortcut
#
# Why this helps:
#   1. GRADIENT HIGHWAY: gradient flows directly back through + x term
#      dL/dx = dL/d(F+x) * 1 = gradient passes unchanged
#   2. IDENTITY INIT: F(x) starts near zero → output ≈ x at initialization
#      The network learns REFINEMENTS on the identity, not from scratch
#   3. DEPTH: ResNet-152 (152 layers!) was trained stably with skip connections
#
# Projection shortcut:
#   If in_channels ≠ out_channels OR stride > 1,
#   we project x with a 1×1 conv to match dimensions.

section("SECTION 4 — Residual Connections (ResNet Blocks)")

class ResidualBlock(nn.Module):
    """
    Basic ResNet block with skip connection.
    Architecture: x → [Conv→BN→ReLU→Conv→BN] + x → ReLU → output
                        ↑__________________________↑
                              shortcut (+ x)
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # Main path: two Conv-BN-ReLU blocks
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)

        # Shortcut path: identity OR 1×1 conv to match dimensions
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            # Dimensions don't match → project with 1×1 conv
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)   # shortcut branch

        out = self.relu(self.bn1(self.conv1(x)))   # Conv1
        out = self.bn2(self.conv2(out))             # Conv2 (no ReLU yet!)

        out = out + identity           # ADD residual ← this is the key line
        out = self.relu(out)           # ReLU after addition
        return out

# Test
res_block = ResidualBlock(32, 64, stride=2)
x_res = torch.randn(4, 32, 16, 16)
out_res = res_block(x_res)
print(f"\n  ResidualBlock(32→64, stride=2): {x_res.shape} → {out_res.shape}")
print(f"  Main path: {x_res.shape} → conv1 → conv2 → + identity → output")
print(f"  Shortcut:  {x_res.shape} → 1×1 conv (projection) → identity")
print(f"  Parameters: {sum(p.numel() for p in res_block.parameters()):,}")

# Verify gradient flows through shortcut
x_grad_test = torch.randn(2, 32, 16, 16, requires_grad=True)
out_grad = res_block(x_grad_test)
out_grad.sum().backward()
print(f"\n  Gradient through residual block:")
print(f"  x.grad is not None: {x_grad_test.grad is not None}")
print(f"  x.grad norm: {x_grad_test.grad.norm():.4f}  (should be non-zero!)")


# =============================================================================
# SECTION 5 — FULL CNN ARCHITECTURE (RESNET-INSPIRED)
# =============================================================================
#
# ARCHITECTURE:
#   Input (B, 3, 32, 32)   — 3-channel RGB images, 32×32
#   Stem: Conv(3→32, k=3)  — initial feature extraction
#   Stage 1: 2× Res(32→32) — learn low-level features (edges, textures)
#   Stage 2: 2× Res(32→64, stride=2)  — medium features (shapes), halve size
#   Stage 3: 2× Res(64→128, stride=2) — high-level features, halve size
#   GlobalAvgPool          — (B, 128, 8, 8) → (B, 128)
#   Linear(128, num_classes) — final classification

section("SECTION 5 — Full CNN Architecture")

class SmallResNet(nn.Module):
    """
    ResNet-inspired CNN for image classification.
    Works on 32×32 images (CIFAR-style).

    Architecture:
      Stem → Stage1 → Stage2 → Stage3 → GlobalAvgPool → Classifier
    """
    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()

        # Stem: initial convolution to extract basic features
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )  # (B, 3, 32, 32) → (B, 32, 32, 32)

        # Stage 1: two ResBlocks at 32 channels, same spatial size
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 32)
        )  # (B, 32, 32, 32) → (B, 32, 32, 32)

        # Stage 2: two ResBlocks, double channels, halve spatial (stride=2)
        self.stage2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64)
        )  # (B, 32, 32, 32) → (B, 64, 16, 16)

        # Stage 3: two ResBlocks, double channels again, halve spatial
        self.stage3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128)
        )  # (B, 64, 16, 16) → (B, 128, 8, 8)

        # Global Average Pooling: (B, 128, 8, 8) → (B, 128)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier: simple linear layer
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        # Weight initialization (He init for ReLU networks)
        self._initialize_weights()

    def _initialize_weights(self):
        """
        He initialization: W ~ N(0, sqrt(2/fan_in))
        Designed for ReLU activations.
        Prevents exploding/vanishing activations at initialization.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.stem(x)       # (B, 32, 32, 32)
        x = self.stage1(x)     # (B, 32, 32, 32)
        x = self.stage2(x)     # (B, 64, 16, 16)
        x = self.stage3(x)     # (B, 128, 8, 8)
        x = self.global_avg_pool(x)      # (B, 128, 1, 1)
        x = x.view(x.shape[0], -1)       # (B, 128) — flatten
        x = self.classifier(x)           # (B, num_classes)
        return x

cnn = SmallResNet(num_classes=10).to(device)

print(f"\n  SmallResNet architecture:")
print(cnn)
total_params = sum(p.numel() for p in cnn.parameters())
print(f"\n  Total parameters: {total_params:,}")

# Trace shapes through the network
dummy = torch.randn(4, 3, 32, 32).to(device)
print(f"\n  Shape trace (batch=4, RGB, 32×32):")
with torch.no_grad():
    x = dummy
    x = cnn.stem(x);   print(f"  After stem   : {x.shape}")
    x = cnn.stage1(x); print(f"  After stage1 : {x.shape}")
    x = cnn.stage2(x); print(f"  After stage2 : {x.shape}")
    x = cnn.stage3(x); print(f"  After stage3 : {x.shape}")
    x = cnn.global_avg_pool(x); print(f"  After GAP    : {x.shape}")
    x = x.view(x.shape[0], -1); print(f"  After flatten: {x.shape}")
    x = cnn.classifier(x); print(f"  After classif: {x.shape}")


# =============================================================================
# SECTION 6 — IMAGE CLASSIFIER: FULL TRAINING PIPELINE
# =============================================================================

section("SECTION 6 — Train Image Classifier")

class SyntheticCIFAR(Dataset):
    """
    Synthetic CIFAR-like dataset: 32×32 RGB images, 10 classes.
    In real projects: torchvision.datasets.CIFAR10(root='.', download=True)
    """
    def __init__(self, n_samples=2000, num_classes=10):
        torch.manual_seed(42)
        self.images = torch.rand(n_samples, 3, 32, 32)
        self.labels = torch.randint(0, num_classes, (n_samples,), dtype=torch.long)
        # Add class-specific signal (so model can actually learn something)
        for cls in range(num_classes):
            mask = (self.labels == cls)
            self.images[mask, cls % 3] += 0.3   # class influences a channel

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

# Data
full_data = SyntheticCIFAR(n_samples=800)
train_size = int(0.8 * len(full_data))
val_size   = len(full_data) - train_size
train_ds, val_ds = torch.utils.data.random_split(full_data, [train_size, val_size])
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=128, shuffle=False, num_workers=0)

# Model, loss, optimizer
cnn = SmallResNet(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-2,
    steps_per_epoch=len(train_loader), epochs=5
)

@torch.no_grad()
def validate_cnn(model, loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out   = model(X)
        total_loss += criterion(out, y).item()
        correct    += out.argmax(dim=1).eq(y).sum().item()
        total      += len(y)
    return total_loss / len(loader), correct / total

N_EPOCHS = 5
print(f"\n  Training SmallResNet ({total_params:,} params) — {N_EPOCHS} epochs")
print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>9}")
print(f"  {'-'*60}")

for epoch in range(N_EPOCHS):
    cnn.train()
    tr_loss, tr_correct, tr_total = 0.0, 0, 0

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out   = cnn(X)
        loss  = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cnn.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        tr_loss    += loss.item()
        tr_correct += out.detach().argmax(dim=1).eq(y).sum().item()
        tr_total   += len(y)

    tr_loss /= len(train_loader)
    tr_acc   = tr_correct / tr_total
    v_loss, v_acc = validate_cnn(cnn, val_loader)

    if epoch % 4 == 0 or epoch == N_EPOCHS - 1:
        print(f"  {epoch:>6} | {tr_loss:>11.4f} | {tr_acc:>10.4f} | {v_loss:>10.4f} | {v_acc:>9.4f}")

# =============================================================================
# SECTION 7 — VISUALIZING WHAT CNNs LEARN
# =============================================================================
#
# THEORY:
# CNNs learn a hierarchy of features:
#   Early layers  → edges, corners, color blobs
#   Middle layers → textures, shapes, parts
#   Deep layers   → object-level features
#
# You can visualize learned filters and feature maps to understand
# what the network has learned.

section("SECTION 7 — What CNNs Learn")

# Inspect learned filters in the stem conv layer
stem_weights = cnn.stem[0].weight.data  # (32, 3, 3, 3)
print(f"\n  Stem conv layer weights shape: {stem_weights.shape}")
print(f"  (32 filters, each 3×3 with 3 RGB channels)")
print(f"\n  Filter statistics:")
print(f"  Mean: {stem_weights.mean():.4f}")
print(f"  Std:  {stem_weights.std():.4f}")
print(f"  Min:  {stem_weights.min():.4f}")
print(f"  Max:  {stem_weights.max():.4f}")

# Feature map statistics through stages
print(f"\n  Feature map statistics (batch of 4 random images):")
test_imgs = torch.randn(4, 3, 32, 32).to(device)
with torch.no_grad():
    cnn.eval()
    fm_stem   = cnn.stem(test_imgs)
    fm_stage1 = cnn.stage1(fm_stem)
    fm_stage2 = cnn.stage2(fm_stage1)
    fm_stage3 = cnn.stage3(fm_stage2)

print(f"  {'Stage':>10} | {'Shape':>18} | {'Mean':>8} | {'Std':>8} | {'Sparsity (=0%)'}")
print(f"  {'-'*65}")
for name, fm in [('stem', fm_stem), ('stage1', fm_stage1), ('stage2', fm_stage2), ('stage3', fm_stage3)]:
    sparsity = (fm == 0).float().mean().item() * 100
    print(f"  {name:>10} | {str(fm.shape):>18} | {fm.mean():>8.4f} | {fm.std():>8.4f} | {sparsity:>6.1f}%")

print(f"\n  Sparsity increases through layers — ReLU zeros out negative activations.")
print(f"  Deep layers represent more abstract, sparse features.")

# Receptive field analysis
print(f"\n  Receptive Field Analysis:")
print(f"  (How many input pixels influence one output pixel)")
print(f"\n  {'Layer':>20} | {'Receptive Field':>16}")
print(f"  {'-'*40}")
rf = 1
for name, k, s in [
    ('stem conv3x3', 3, 1),
    ('stage1 res1 conv1', 3, 1),
    ('stage1 res1 conv2', 3, 1),
    ('stage1 res2 conv1', 3, 1),
    ('stage1 res2 conv2', 3, 1),
    ('stage2 stride=2 conv1', 3, 2),
    ('stage2 conv2', 3, 1),
]:
    rf = rf + (k - 1) * s
    print(f"  {name:>20} | {rf:>14}px")
print(f"\n  By stage3: each output neuron sees a large chunk of the input!")


section("PHASE E COMPLETE")
print("""
  ✅ Convolution mechanics (kernel, stride, padding, output size formula)
  ✅ Manual conv = filter sliding over input, computing dot products
  ✅ Weight sharing: 864 params vs 154M for fully connected — 178,000x less!
  ✅ Pooling: MaxPool, AvgPool, GlobalAvgPool
  ✅ ConvBlock: Conv → BN → ReLU (standard building block)
  ✅ Residual connections: gradient highway through skip connections
  ✅ ResidualBlock: identity shortcut + projection shortcut
  ✅ SmallResNet: 3 stages of residual blocks + global avg pool
  ✅ He weight initialization for ReLU networks
  ✅ Full training pipeline with OneCycleLR scheduler
  ✅ Feature map analysis: sparsity and receptive fields

  CNN Key Equations:
    H_out = floor((H_in + 2P - D*(K-1) - 1) / S + 1)
    Params = K² × C_in × C_out + C_out
    ResBlock: output = ReLU(F(x) + shortcut(x))

  NEXT: Phase F — Transformers (Attention, Embeddings, Mini Transformer)
""")
