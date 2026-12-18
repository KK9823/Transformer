import torch.nn as nn
import torch.nn.functional as F


# Causal multi-head self-attention
# All heads are computed at once: one Linear layer makes Q, K and V for every head,
# then the tensors are reshaped so each head is its own "batch" dimension.
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.dropout_p = dropout

        # Learned projections for Q, K and V of all heads, fused into one layer
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)

        # Final linear projection
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)
        B, T, C = x.shape
        d_head = C // self.n_heads

        # Make Q, K, V: each (B, T, d_model)
        Q, K, V = self.qkv(x).split(C, dim=-1)

        # Split into heads: (B, T, d_model) -> (B, n_heads, T, d_head)
        Q = Q.view(B, T, self.n_heads, d_head).transpose(1, 2)
        K = K.view(B, T, self.n_heads, d_head).transpose(1, 2)
        V = V.view(B, T, self.n_heads, d_head).transpose(1, 2)

        # softmax(Q @ K^T / sqrt(d_head) + causal mask) @ V, with dropout on the attention weights
        # is_causal=True means each position can only attend to itself and earlier positions
        out = F.scaled_dot_product_attention(
            Q, K, V,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True
        )  # (B, n_heads, T, d_head)

        # Concatenate heads back together: (B, n_heads, T, d_head) -> (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Final projection
        return self.dropout(self.W_O(out))
