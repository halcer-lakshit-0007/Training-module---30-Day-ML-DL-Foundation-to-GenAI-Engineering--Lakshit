"""NumPy scaled dot-product attention and multi-head attention."""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class AttentionTrace:
    queries: np.ndarray
    keys: np.ndarray
    values: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    output: np.ndarray
    shape_notes: str


def scaled_dot_product_attention(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute attention output and weight matrix.

    Args:
        queries: shape (..., seq_len_q, d_k)
        keys:    shape (..., seq_len_k, d_k)
        values:  shape (..., seq_len_v, d_v) - seq_len_k == seq_len_v
        mask:    optional boolean mask of shape (..., seq_len_q, seq_len_k);
                 True positions are masked out.

    Returns:
        output:  shape (..., seq_len_q, d_v)
        weights: shape (..., seq_len_q, seq_len_k)
    """
    d_k = keys.shape[-1]
    scores = queries @ keys.swapaxes(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, -1e9, scores)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    output = weights @ values
    return output, weights


def single_head_trace(seq_len: int = 6, d_k: int = 8, d_v: int = 8) -> AttentionTrace:
    """Run a single attention head and return full trace."""
    rng = np.random.default_rng(17)
    queries = rng.normal(0, 1, (seq_len, d_k))
    keys = rng.normal(0, 1, (seq_len, d_k))
    values = rng.normal(0, 1, (seq_len, d_v))
    output, weights = scaled_dot_product_attention(queries, keys, values)
    return AttentionTrace(
        queries=queries,
        keys=keys,
        values=values,
        scores=queries @ keys.T / math.sqrt(d_k),
        weights=weights,
        output=output,
        shape_notes=(
            f"Q({queries.shape}) @ K({keys.shape}.T) -> scores({seq_len},{seq_len})\n"
            f"softmax(scores/{math.sqrt(d_k):.1f}) -> weights({seq_len},{seq_len})\n"
            f"weights @ V({values.shape}) -> output({seq_len},{d_v})"
        ),
    )


def causal_mask(seq_len: int) -> np.ndarray:
    """Return a boolean causal mask: True masks out future positions."""
    return np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)


class MultiHeadAttention:
    """Multi-head attention with learned projections (NumPy)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        random_state: int = 17,
    ):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        rng = np.random.default_rng(random_state)
        scale = 0.1
        self.W_q = rng.normal(0, scale, (d_model, d_model))
        self.W_k = rng.normal(0, scale, (d_model, d_model))
        self.W_v = rng.normal(0, scale, (d_model, d_model))
        self.W_o = rng.normal(0, scale, (d_model, d_model))

    def forward(
        self,
        x: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply multi-head attention.

        Args:
            x:    shape (batch, seq_len, d_model)
            mask: optional boolean mask (batch, 1, seq_len, seq_len)

        Returns:
            output: shape (batch, seq_len, d_model)
            weights: shape (batch, num_heads, seq_len, seq_len)
        """
        batch, seq_len, _ = x.shape

        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        Q = Q.reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K = K.reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(batch, seq_len, self.num_heads, self.d_v).transpose(0, 2, 1, 3)

        out, weights = scaled_dot_product_attention(Q, K, V, mask)
        # out: (batch, num_heads, seq_len, d_v)

        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)
        return out @ self.W_o, weights