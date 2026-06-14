# =============================================================================
# PHASE F — TRANSFORMERS
# =============================================================================
#
# WHAT YOU'LL LEARN:
#   - Why Transformers replaced RNNs
#   - Token embeddings and positional encoding
#   - Self-Attention: Q, K, V and scaled dot-product attention
#   - Multi-Head Attention (MHA)
#   - Feed-Forward sublayer
#   - Transformer encoder block
#   - Layer Normalization (pre-norm vs post-norm)
#   - Build: Mini GPT-style character-level language model
#
# WHY TRANSFORMERS MATTER:
#   Every major model since 2018 is Transformer-based:
#     BERT (2018), GPT-2 (2019), GPT-3 (2020), ViT (2020),
#     GPT-4 (2023), Claude (2023-), Gemini, Llama, etc.
#
#   Before Transformers: RNNs/LSTMs processed sequences token-by-token.
#     Problem 1: Can't parallelize (must process left to right)
#     Problem 2: Long-range dependencies fade over distance
#     Problem 3: Slow to train on long sequences
#
#   Transformers: process ALL tokens simultaneously.
#     Every token attends to every other token in parallel.
#     Distance doesn't matter: token 1 can directly attend to token 500.
#     Fully parallelizable on GPU → scales with compute.
#
# THE PAPER: "Attention Is All You Need" — Vaswani et al., 2017
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def section(title):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)

def subsection(title):
    print(f"\n  --- {title} ---")


# =============================================================================
# SECTION 1 — EMBEDDINGS
# =============================================================================
#
# THEORY:
# Tokens (words, characters, subwords) are discrete — they can't be fed
# directly into a neural network. We need continuous vector representations.
#
# nn.Embedding is a LOOKUP TABLE:
#   - vocab_size rows, each of size embed_dim
#   - Integer token id → look up the corresponding row
#   - These vectors are LEARNED during training
#
# Why embeddings work:
#   Similar words get similar vectors (dog ≈ cat ≈ puppy)
#   Algebraic relationships emerge: king - man + woman ≈ queen
#   This is called the "distributional hypothesis":
#   words that appear in similar contexts have similar meanings.
#
# Token embedding: maps token id → dense vector
# Positional encoding: adds position information (order matters in language!)
#
# POSITIONAL ENCODING:
#   Self-attention is PERMUTATION INVARIANT (order doesn't matter by itself).
#   "The cat sat on the mat" vs "Mat the cat on the sat" — same tokens!
#   We add positional information to break this symmetry.
#
#   Sinusoidal encoding (original paper):
#     PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#     PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#   Learned encoding: just another nn.Embedding (common in GPT)

section("SECTION 1 — Token Embeddings and Positional Encoding")

subsection("Token Embeddings")

vocab_size = 50   # 50 unique tokens (e.g., ASCII printable chars)
embed_dim  = 16
seq_len    = 10   # sequence of 10 tokens
batch_size = 4

token_embedding = nn.Embedding(vocab_size, embed_dim)

# Input: integer token ids
token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))  # (B, T)
token_embs = token_embedding(token_ids)                           # (B, T, D)

print(f"\n  Token Embedding(vocab={vocab_size}, dim={embed_dim}):")
print(f"  Input token IDs shape  : {token_ids.shape}   (B, T)")
print(f"  Output embeddings shape: {token_embs.shape}  (B, T, D)")
print(f"  Embedding table shape  : {token_embedding.weight.shape} (vocab, D)")
print(f"  Parameters             : {token_embedding.weight.numel():,}")

# Show that id→vector is a lookup
print(f"\n  Token 0 → {token_embedding.weight[0].detach().numpy().round(3)}")
print(f"  Token 1 → {token_embedding.weight[1].detach().numpy().round(3)}")
print(f"  (These will be learned to encode semantic similarity)")

subsection("Sinusoidal Positional Encoding")

class SinusoidalPositionalEncoding(nn.Module):
    """
    From "Attention Is All You Need" (Vaswani et al., 2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Properties:
    - Unique encoding for each position
    - Smooth (nearby positions have similar encodings)
    - Extrapolates to unseen lengths (unlike learned PE)
    - Different frequencies allow model to attend at different scales
    """
    def __init__(self, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build the PE table once and register as a buffer (not a parameter)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # (T, 1)
        # Frequency: 10000^(2i/d) = exp(2i * -log(10000)/d)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)  # even dimensions: sin
        pe[:, 1::2] = torch.cos(position * div_term)  # odd dimensions: cos
        pe = pe.unsqueeze(0)  # (1, T, D) — broadcast over batch

        # Register buffer: saved in state_dict but NOT a parameter (no gradient)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, D)
        x = x + self.pe[:, :x.shape[1], :]   # add positional encoding
        return self.dropout(x)

pos_enc = SinusoidalPositionalEncoding(d_model=16, max_seq_len=512)

print(f"\n  Sinusoidal PE shape: {pos_enc.pe.shape}")
print(f"\n  PE for first 4 positions (first 8 dims):")
for pos in range(4):
    print(f"  pos={pos}: {pos_enc.pe[0, pos, :8].numpy().round(3)}")

print(f"\n  Notice: nearby positions have similar encodings")
dist_01 = torch.dist(pos_enc.pe[0, 0], pos_enc.pe[0, 1]).item()
dist_05 = torch.dist(pos_enc.pe[0, 0], pos_enc.pe[0, 5]).item()
dist_10 = torch.dist(pos_enc.pe[0, 0], pos_enc.pe[0, 10]).item()
print(f"  dist(pos0, pos1)  = {dist_01:.3f}")
print(f"  dist(pos0, pos5)  = {dist_05:.3f}")
print(f"  dist(pos0, pos10) = {dist_10:.3f}")
print(f"  Farther apart → less similar encodings ✓")


# =============================================================================
# SECTION 2 — SELF-ATTENTION
# =============================================================================
#
# THEORY:
# Self-attention allows each token to look at ALL other tokens and decide
# how much to "attend" to each one.
#
# INTUITION:
#   "The animal didn't cross the street because it was too tired."
#   What does "it" refer to? → "animal" (not "street")
#   Self-attention lets "it" attend strongly to "animal".
#
# MECHANISM:
#   For each token, compute THREE vectors:
#     Q (Query):  "What am I looking for?"
#     K (Key):    "What do I contain?"
#     V (Value):  "What do I send if attended to?"
#
#   These come from linear projections of the input:
#     Q = X @ W_Q    (B, T, d_k)
#     K = X @ W_K    (B, T, d_k)
#     V = X @ W_V    (B, T, d_v)
#
# SCALED DOT-PRODUCT ATTENTION:
#   Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
#
#   Step by step:
#     1. Q @ K^T           — raw similarity scores (B, T, T)
#                            score[i,j] = how much token i wants to attend to j
#     2. / sqrt(d_k)       — scale to prevent softmax saturation
#                            (dot products grow with d_k → need to normalize)
#     3. softmax(...)      — convert scores to attention weights (sum to 1)
#     4. @ V               — weighted sum of values
#
# CAUSAL MASKING (for language models):
#   Token at position t can only attend to positions ≤ t (no future peeking)
#   Apply -inf to future positions before softmax → 0 after softmax

section("SECTION 2 — Scaled Dot-Product Self-Attention")

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Core attention function.
    Q: (B, T, d_k)
    K: (B, T, d_k)
    V: (B, T, d_v)
    mask: (B, T, T) or (T, T) — True means MASKED (ignored)
    Returns: (B, T, d_v) attended output, (B, T, T) attention weights
    """
    d_k = Q.shape[-1]

    # Step 1: raw similarity scores
    scores = Q @ K.transpose(-2, -1)   # (B, T, T)
    # transpose(-2,-1) swaps last two dims: (B, T, d_k) → (B, d_k, T)

    # Step 2: scale
    scores = scores / math.sqrt(d_k)   # prevent saturation

    # Step 3: apply mask (for causal attention or padding)
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
        # masked_fill: where mask=True, fill with -inf → softmax gives 0

    # Step 4: softmax to get attention weights
    attn_weights = F.softmax(scores, dim=-1)  # (B, T, T), rows sum to 1

    # Step 5: weighted sum of values
    output = attn_weights @ V   # (B, T, T) @ (B, T, d_v) → (B, T, d_v)

    return output, attn_weights

# Test attention
B, T, d_k = 2, 6, 16
Q = torch.randn(B, T, d_k)
K = torch.randn(B, T, d_k)
V = torch.randn(B, T, d_k)

out, weights = scaled_dot_product_attention(Q, K, V)

print(f"\n  Scaled Dot-Product Attention:")
print(f"  Q shape: {Q.shape}  K shape: {K.shape}  V shape: {V.shape}")
print(f"  Output shape: {out.shape}")
print(f"  Attention weights shape: {weights.shape}  (B, T, T)")
print(f"\n  Attention weights for sample 0 (each row sums to 1):")
print(f"  {weights[0].detach().numpy().round(3)}")
print(f"  Row sums: {weights[0].sum(dim=-1).detach().numpy().round(4)}")

# Causal mask (autoregressive / decoder)
subsection("Causal Mask for Language Modeling")

def make_causal_mask(T):
    """
    Returns upper triangular mask (True where we want to BLOCK attention).
    Token at position i can only attend to positions j <= i.
    """
    mask = torch.ones(T, T, dtype=torch.bool)
    mask = torch.triu(mask, diagonal=1)  # upper triangle (excluding diagonal)
    return mask  # shape (T, T)

causal_mask = make_causal_mask(6)
print(f"\n  Causal mask (6×6) — True=blocked (future tokens):")
print(f"  {causal_mask.int().numpy()}")
print(f"  Token 0 can only attend to: [0]")
print(f"  Token 3 can only attend to: [0, 1, 2, 3]")

# Apply causal attention
out_causal, weights_causal = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
print(f"\n  Causal attention weights row 3 (token 3 attends to tokens 0-3):")
print(f"  {weights_causal[0, 3].detach().numpy().round(3)}")
print(f"  Future positions: {weights_causal[0, 3, 4:].detach().numpy().round(6)}  (should be ~0)")


# =============================================================================
# SECTION 3 — MULTI-HEAD ATTENTION
# =============================================================================
#
# THEORY:
# Single-head attention learns ONE way to aggregate context.
# Multi-head attention runs H attention heads IN PARALLEL, then concatenates.
#
# Why multiple heads?
#   Different heads can specialize in different types of relationships:
#     Head 1: local syntactic dependencies ("the" → "cat")
#     Head 2: long-range semantic dependencies ("it" → "animal")
#     Head 3: positional relationships
#     Head 4: coreference resolution
#
# MECHANISM:
#   For h=1..H:
#     Q_h = X @ W_Q^h    (B, T, d_k)  where d_k = d_model / H
#     K_h = X @ W_K^h
#     V_h = X @ W_V^h
#     head_h = Attention(Q_h, K_h, V_h)    (B, T, d_k)
#
#   MultiHead = concat(head_1, ..., head_H) @ W_O    (B, T, d_model)
#
# EFFICIENCY:
#   All heads computed simultaneously using a single large matrix multiply.
#   Reshape and split, rather than H separate projections.

section("SECTION 3 — Multi-Head Attention")

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention module.

    d_model: total embedding dimension
    n_heads: number of attention heads
    d_k = d_v = d_model / n_heads  (each head gets a slice)

    Architecture:
      X → (Q, K, V projections) → split into n_heads → attention → concat → output proj
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads   # dimension per head

        # Projections for Q, K, V — all heads combined in ONE matrix
        # This is more efficient than n_heads separate nn.Linear layers
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection: combines all heads back to d_model
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        x:    (B, T, d_model)
        mask: (T, T) causal mask
        Returns: (B, T, d_model)
        """
        B, T, _ = x.shape

        # Project to Q, K, V — all heads in one shot
        Q = self.W_q(x)   # (B, T, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # Split into n_heads by reshaping
        # (B, T, d_model) → (B, T, n_heads, d_k) → (B, n_heads, T, d_k)
        Q = Q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        # Now each tensor is: (B, n_heads, T, d_k)

        # Scaled dot-product attention for ALL heads simultaneously
        scale = math.sqrt(self.d_k)
        scores = (Q @ K.transpose(-2, -1)) / scale   # (B, n_heads, T, T)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        out = attn_weights @ V   # (B, n_heads, T, d_k)

        # Concatenate heads: (B, n_heads, T, d_k) → (B, T, n_heads*d_k) = (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # Final output projection
        out = self.W_o(out)   # (B, T, d_model)
        return out, attn_weights

# Test MHA
d_model, n_heads, T, B = 32, 4, 10, 2
mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
x_mha = torch.randn(B, T, d_model)
out_mha, attn = mha(x_mha, mask=make_causal_mask(T))

print(f"\n  MultiHeadAttention(d_model={d_model}, n_heads={n_heads}):")
print(f"  Input:  {x_mha.shape}")
print(f"  Output: {out_mha.shape}")
print(f"  Attention weights: {attn.shape}  (B, n_heads, T, T)")
print(f"  d_k per head: {d_model // n_heads}")
print(f"  Parameters: {sum(p.numel() for p in mha.parameters()):,}")

print(f"\n  Head 0 attention weights (causal):")
print(f"  {attn[0, 0].detach().numpy().round(3)}")


# =============================================================================
# SECTION 4 — FEED-FORWARD SUBLAYER
# =============================================================================
#
# THEORY:
# After attention (which mixes information across tokens), a Feed-Forward
# Network (FFN) processes EACH TOKEN INDEPENDENTLY.
#
# Architecture: Linear(d_model → 4*d_model) → GELU → Linear(4*d_model → d_model)
#
# Why 4×?
#   The original paper uses 4× expansion. Empirically found to work well.
#   This gives each token capacity to transform its representation.
#
# Why GELU?
#   GPT and BERT both use GELU (smoother than ReLU, slightly better in practice).
#
# Think of it as: attention = routing information, FFN = processing information.

section("SECTION 4 — Feed-Forward Sublayer")

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    Operates IDENTICALLY on each position (hence 'position-wise').
    d_model → 4*d_model → d_model (with GELU activation)
    """
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model   # standard: 4× expansion
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),               # GPT-style (original paper used ReLU)
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: (B, T, d_model)
        # nn.Linear applied identically to each of the T positions
        return self.net(x)   # → (B, T, d_model)

ff = FeedForward(d_model=32)
x_ff = torch.randn(2, 10, 32)
out_ff = ff(x_ff)
print(f"\n  FeedForward(d_model=32, d_ff=128):")
print(f"  Input:  {x_ff.shape}")
print(f"  Output: {out_ff.shape}  (same shape — transforms each token)")
print(f"  Parameters: {sum(p.numel() for p in ff.parameters()):,}")
print(f"  Expansion: 32 → 128 → 32  (4× bottleneck)")


# =============================================================================
# SECTION 5 — TRANSFORMER BLOCK
# =============================================================================
#
# THEORY:
# A Transformer block stacks:
#   1. Multi-Head Attention   (mix information across tokens)
#   2. Feed-Forward Network   (process each token independently)
#
# CRITICAL: Residual connections AND Layer Normalization around EACH sublayer.
#
# Two variants:
#   POST-NORM (original paper): x → SubLayer(x) → x + sublayer → LayerNorm
#   PRE-NORM (modern, GPT-style): x → LayerNorm → SubLayer(x) → x + sublayer
#
#   Pre-norm is more stable for training (recommended).
#
# Layer Normalization:
#   Normalizes across the FEATURE dimension (not batch dimension).
#   LayerNorm(x) = (x - mean) / std * gamma + beta
#   where mean and std are computed per sample per position.
#   Works for variable-length sequences (unlike BatchNorm).

section("SECTION 5 — Transformer Block")

class TransformerBlock(nn.Module):
    """
    Single Transformer block (decoder-style, with causal attention).

    Pre-norm architecture:
      x → LayerNorm → MultiHeadAttn → + x (residual)
      x → LayerNorm → FeedForward   → + x (residual)

    This is the fundamental building block of GPT.
    Stack N of these to get GPT-N.
    """
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()

        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff   = FeedForward(d_model, d_ff, dropout)

        # Pre-norm: normalize BEFORE attention and FFN
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # Branch 1: attention with residual
        attn_out, _ = self.attn(self.norm1(x), mask)   # Pre-norm then attention
        x = x + attn_out                                # Residual connection

        # Branch 2: FFN with residual
        x = x + self.ff(self.norm2(x))                 # Pre-norm then FFN

        return x

# Test
block = TransformerBlock(d_model=32, n_heads=4)
x_block = torch.randn(2, 10, 32)
out_block = block(x_block, mask=make_causal_mask(10))
print(f"\n  TransformerBlock(d_model=32, n_heads=4):")
print(f"  Input:  {x_block.shape}")
print(f"  Output: {out_block.shape}  (same shape always!)")
print(f"  Parameters: {sum(p.numel() for p in block.parameters()):,}")

# LayerNorm visualization
ln = nn.LayerNorm(8)
x_ln = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
out_ln = ln(x_ln)
print(f"\n  LayerNorm example:")
print(f"  Input:  {x_ln.numpy()}")
print(f"  Output: {out_ln.detach().numpy().round(4)}")
print(f"  Mean≈0: {out_ln.mean():.6f}  Std≈1: {out_ln.std():.4f}")


# =============================================================================
# SECTION 6 — MINI GPT (CHARACTER-LEVEL LANGUAGE MODEL)
# =============================================================================
#
# THEORY:
# We build a character-level language model:
#   Input:  a sequence of characters
#   Output: probability distribution over NEXT character at each position
#
# Training objective (language modeling):
#   Given "hello worl", predict the next character at each step:
#   "h" → predict "e"
#   "he" → predict "l"
#   "hel" → predict "l"
#   ...
#
# This is CAUSAL language modeling — the GPT objective.
# The causal mask ensures the model can't "cheat" by seeing the future.
#
# Architecture:
#   chars → Token Embedding + Positional Encoding
#   → N × TransformerBlock (with causal mask)
#   → LayerNorm
#   → Linear(d_model, vocab_size) → logits
#   → CrossEntropyLoss

section("SECTION 6 — Mini GPT (Character-Level Language Model)")

class MiniGPT(nn.Module):
    """
    GPT-style character-level language model.

    Given a sequence of token IDs, predicts the NEXT token at each position.
    Uses causal (autoregressive) masking — can't see future tokens.

    GPT-2 uses the same architecture scaled up:
      GPT-2 small: n_layers=12, d_model=768, n_heads=12, d_ff=3072
      GPT-2 large: n_layers=36, d_model=1280, n_heads=20
      GPT-4:       ~1.8T parameters, mixture-of-experts
    """
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_seq_len, dropout=0.1):
        super().__init__()
        self.d_model   = d_model
        self.max_seq_len = max_seq_len

        # Token embedding: integer id → dense vector
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # Learned positional embedding (GPT-style, not sinusoidal)
        self.pos_emb   = nn.Embedding(max_seq_len, d_model)

        self.drop_emb  = nn.Dropout(dropout)

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff=4*d_model, dropout=dropout)
            for _ in range(n_layers)
        ])

        # Final layer norm (before output projection)
        self.norm_final = nn.LayerNorm(d_model)

        # Language model head: d_model → vocab_size
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share weights between token embedding and lm_head
        # THEORY: Encourages similar representations for input and output.
        # Used in GPT-2, reduces parameter count.
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        """GPT-style weight initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        """
        token_ids: (B, T) — integer token IDs
        targets:   (B, T) — next token IDs (for training)
        Returns:   logits (B, T, vocab_size) + optional loss
        """
        B, T = token_ids.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max {self.max_seq_len}"

        # Embeddings
        tok = self.token_emb(token_ids)              # (B, T, d_model)
        pos = self.pos_emb(torch.arange(T, device=token_ids.device))  # (T, d_model)
        x   = self.drop_emb(tok + pos)              # (B, T, d_model)

        # Causal mask (autoregressive: can't see future)
        mask = make_causal_mask(T).to(token_ids.device)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final norm and output projection
        x = self.norm_final(x)                       # (B, T, d_model)
        logits = self.lm_head(x)                     # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Reshape for CrossEntropyLoss: (B*T, vocab_size) and (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),   # (B*T, V)
                targets.view(-1)                      # (B*T,)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressively generate new tokens.

        temperature: > 1 = more random, < 1 = more deterministic
        top_k: only sample from top-k most likely tokens (nucleus sampling)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to max sequence length
            idx_cond = idx[:, -self.max_seq_len:]

            # Forward pass
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # last position logits

            # Optional top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_token], dim=1)             # append

        return idx


# =============================================================================
# SECTION 7 — TRAIN THE MINI GPT
# =============================================================================

section("SECTION 7 — Train Mini GPT")

# --- Build Vocabulary from Text ---
TEXT = """the quick brown fox jumps over the lazy dog
the dog barked at the fox the fox ran away quickly
the quick fox and the lazy dog lived in a forest
a brown dog chased the fox over the hill and away
the fox was too quick for the dog to catch it"""

# Character-level vocabulary
chars     = sorted(list(set(TEXT)))
vocab_size = len(chars)
stoi      = {c: i for i, c in enumerate(chars)}   # char → int
itos      = {i: c for i, c in enumerate(chars)}   # int → char
encode    = lambda s: [stoi[c] for c in s]
decode    = lambda ids: ''.join([itos[i] for i in ids])

print(f"\n  Text statistics:")
print(f"  Characters: {len(TEXT)}")
print(f"  Vocab size: {vocab_size} unique chars")
print(f"  Vocabulary: {''.join(chars)!r}")

# Encode text
data = torch.tensor(encode(TEXT), dtype=torch.long)
print(f"  Encoded text shape: {data.shape}")
print(f"  Sample: {TEXT[:20]!r} → {encode(TEXT[:20])}")

# --- Character Dataset ---
class CharDataset(Dataset):
    """
    Sliding window over the character sequence.
    Each sample: (context_window) → (next_character_at_each_position)
    """
    def __init__(self, data, block_size):
        self.data       = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx     : idx + self.block_size]          # input
        y = self.data[idx + 1 : idx + self.block_size + 1]      # target (shifted by 1)
        return x, y   # predict y[i] from x[0..i]

BLOCK_SIZE = 32   # context window

dataset     = CharDataset(data, BLOCK_SIZE)
train_size  = int(0.9 * len(dataset))
val_size    = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False)

print(f"\n  Dataset: {len(dataset)} windows of {BLOCK_SIZE} chars")
print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")

x_sample, y_sample = dataset[0]
print(f"\n  Sample: {decode(x_sample.tolist())!r}")
print(f"  Target: {decode(y_sample.tolist())!r}")
print(f"  (Target is shifted by 1: predict next char at each position)")

# --- Model ---
model_config = dict(
    vocab_size   = vocab_size,
    d_model      = 64,
    n_heads      = 4,
    n_layers     = 3,
    max_seq_len  = BLOCK_SIZE,
    dropout      = 0.1
)
gpt = MiniGPT(**model_config).to(device)
total_params = sum(p.numel() for p in gpt.parameters())
print(f"\n  MiniGPT: {total_params:,} parameters")
print(f"  Config: {model_config}")

# --- Training ---
optimizer = optim.AdamW(gpt.parameters(), lr=3e-3, weight_decay=0.1)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

@torch.no_grad()
def estimate_loss(model, loader, max_batches=20):
    model.eval()
    total_loss = 0.0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches: break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / min(max_batches, len(loader))

N_EPOCHS = 20
print(f"\n  Training MiniGPT — {N_EPOCHS} epochs")
print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>10} | {'BPC':>8} | {'LR':>10}")
print(f"  {'-'*55}")
# BPC = bits per character = loss / ln(2): standard LM metric

for epoch in range(N_EPOCHS):
    gpt.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        _, loss = gpt(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
        optimizer.step()

    scheduler.step()

    if epoch % 5 == 0 or epoch == N_EPOCHS - 1:
        tr_loss = estimate_loss(gpt, train_loader)
        v_loss  = estimate_loss(gpt, val_loader)
        bpc     = v_loss / math.log(2)   # convert nats to bits
        lr      = scheduler.get_last_lr()[0]
        print(f"  {epoch:>6} | {tr_loss:>11.4f} | {v_loss:>10.4f} | {bpc:>8.3f} | {lr:>10.6f}")

# --- Text Generation ---
print(f"\n  {'='*60}")
print(f"  TEXT GENERATION (temperature sampling)")
print(f"  {'='*60}")
gpt.eval()
seed_text = "the fox"
seed_ids  = torch.tensor([encode(seed_text)], dtype=torch.long).to(device)

for temp in [0.5, 1.0, 1.5]:
    torch.manual_seed(42)
    generated_ids = gpt.generate(seed_ids.clone(), max_new_tokens=60, temperature=temp, top_k=5)
    generated_text = decode(generated_ids[0].tolist())
    print(f"\n  temp={temp}: {generated_text!r}")

print(f"\n  Lower temperature → more repetitive/predictable")
print(f"  Higher temperature → more creative/random")


# =============================================================================
# SECTION 8 — UNDERSTANDING ATTENTION PATTERNS
# =============================================================================

section("SECTION 8 — Attention Patterns Analysis")

# Analyze attention from the trained model
gpt.eval()
sample_text = "the quick fox"
sample_ids  = torch.tensor([encode(sample_text)], dtype=torch.long).to(device)

# Hook to capture attention weights from first block
attn_weights_captured = {}

def capture_attn(module, input, output):
    # output is (attn_output, attn_weights)
    with torch.no_grad():
        x_hook = input[0]
        Q = module.W_q(module.norm1(x_hook) if hasattr(module, 'norm1') else x_hook)
        K = module.W_k(module.norm1(x_hook) if hasattr(module, 'norm1') else x_hook)
        B_h, T_h, _ = Q.shape
        d_k_h = module.d_k
        n_h   = module.n_heads
        Q_h = Q.view(B_h, T_h, n_h, d_k_h).transpose(1, 2)
        K_h = K.view(B_h, T_h, n_h, d_k_h).transpose(1, 2)
        scores = (Q_h @ K_h.transpose(-2, -1)) / math.sqrt(d_k_h)
        mask_h = make_causal_mask(T_h).to(device)
        scores = scores.masked_fill(mask_h.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn_weights_captured['weights'] = F.softmax(scores, dim=-1).detach().cpu()

hook = gpt.blocks[0].attn.register_forward_hook(capture_attn)

with torch.no_grad():
    gpt(sample_ids)

hook.remove()

if 'weights' in attn_weights_captured:
    w = attn_weights_captured['weights'][0]  # (n_heads, T, T)
    T_s = len(sample_text)
    print(f"\n  Attention weights for: {sample_text!r}")
    print(f"  Chars: {list(sample_text)}")
    print(f"\n  Head 0 attention (rows=query, cols=key):")
    head0 = w[0, :T_s, :T_s]
    print(f"  {'':>6}", end="")
    for c in sample_text:
        print(f"  {c:>5}", end="")
    print()
    for i, qc in enumerate(sample_text):
        print(f"  {qc:>5}:", end="")
        for j in range(len(sample_text)):
            if j <= i:
                print(f"  {head0[i,j].item():>5.2f}", end="")
            else:
                print(f"  {'---':>5}", end="")
        print()


# =============================================================================
# SECTION 9 — TRANSFORMER VARIANTS EXPLAINED
# =============================================================================

section("SECTION 9 — Transformer Variants")
print(f"""
  THE TRANSFORMER FAMILY TREE:
  ─────────────────────────────────────────────────────────────────

  ENCODER-ONLY (BERT-style):
    - Bidirectional attention (every token sees all others)
    - No causal mask
    - Best for: classification, NER, sentence similarity
    - Examples: BERT, RoBERTa, DistilBERT, ELECTRA

  DECODER-ONLY (GPT-style) ← what we built:
    - Causal (autoregressive) attention
    - Best for: text generation, language modeling
    - Examples: GPT-2, GPT-3, GPT-4, Claude, Llama, Mistral

  ENCODER-DECODER (T5/BART-style):
    - Encoder: bidirectional (process the full input)
    - Decoder: causal (generate output autoregressively)
    - Cross-attention: decoder attends to encoder output
    - Best for: translation, summarization, Q&A
    - Examples: T5, BART, mT5

  VISION TRANSFORMERS (ViT):
    - Split image into 16×16 patches
    - Each patch = a "token" (no causal mask needed)
    - Best for: image classification, detection
    - Examples: ViT, DeiT, Swin Transformer

  KEY HYPERPARAMETERS:
  ─────────────────────────────────────────────────────────────────
    d_model   : embedding dimension (e.g., 768 in BERT-base)
    n_heads   : attention heads (e.g., 12 in BERT-base)
    n_layers  : number of transformer blocks (e.g., 12 in BERT-base)
    d_ff      : FFN expansion (usually 4 × d_model)
    max_seq_len: context window (512 BERT, 2048 GPT-2, 128k GPT-4)
    dropout   : regularization (0.1 typical)

  ATTENTION COMPLEXITY:
  ─────────────────────────────────────────────────────────────────
    Time:   O(T² × d_model)   — quadratic in sequence length!
    Memory: O(T²)             — attention matrix T×T
    This is why long contexts are expensive.
    Flash Attention (Dao et al., 2022) reduces memory to O(T).

  SCALING LAWS (Kaplan et al., 2020):
  ─────────────────────────────────────────────────────────────────
    Loss ∝ N^(-0.076) × D^(-0.095)  (N=params, D=data)
    Larger models + more data = lower loss (predictably)
    This motivated GPT-3 (175B), GPT-4, Llama-3 (70B), etc.
""")


section("PHASE F — COMPLETE")
print("""
  Transformers DONE:
    ✅ Token embeddings (nn.Embedding: vocab_size → dense vectors)
    ✅ Sinusoidal positional encoding (sin/cos at different frequencies)
    ✅ Scaled dot-product attention (Q @ K^T / sqrt(d_k)) @ V
    ✅ Causal masking (upper triangular -inf mask)
    ✅ Multi-Head Attention (H parallel heads → concat → project)
    ✅ Feed-Forward sublayer (d_model → 4d_model → d_model, GELU)
    ✅ Layer Normalization (normalize per position, not per batch)
    ✅ Pre-norm Transformer block (LN → Attn → residual, LN → FF → residual)
    ✅ Weight tying (share input embedding and output projection)
    ✅ MiniGPT character-level LM (vocab=∼30, d=64, heads=4, layers=3)
    ✅ Autoregressive generation with temperature and top-k sampling
    ✅ Attention pattern visualization
    ✅ Transformer family tree (BERT vs GPT vs T5 vs ViT)
""")
