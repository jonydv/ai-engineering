from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def causal_mask(seq_len: int) -> np.ndarray:
    """Boolean mask where True marks future positions that cannot be attended to."""
    return np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V."""
    d_k = q.shape[-1]
    scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(float(d_k))
    if mask is not None:
        scores = np.where(mask, -1e9, scores)
    weights = softmax(scores, axis=-1)
    output = weights @ v
    return output, weights


class MultiHeadSelfAttention:
    """Pure-NumPy Multi-Head Causal Self-Attention for transparent inspection & unit testing."""

    def __init__(self, d_model: int = 32, num_heads: int = 4, seed: int = 42) -> None:
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.w_q = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)
        self.w_k = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)
        self.w_v = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)
        self.w_o = rng.normal(0, scale, size=(d_model, d_model)).astype(np.float32)

    def forward(self, x: np.ndarray, *, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass on input embeddings `x` of shape (seq_len, d_model)."""
        seq_len, _ = x.shape
        q = (x @ self.w_q).reshape(seq_len, self.num_heads, self.d_head).transpose(1, 0, 2)
        k = (x @ self.w_k).reshape(seq_len, self.num_heads, self.d_head).transpose(1, 0, 2)
        v = (x @ self.w_v).reshape(seq_len, self.num_heads, self.d_head).transpose(1, 0, 2)

        mask = causal_mask(seq_len) if causal else None
        out, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        merged = out.transpose(1, 0, 2).reshape(seq_len, self.d_model)
        return merged @ self.w_o, weights
