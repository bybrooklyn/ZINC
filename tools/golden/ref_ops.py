"""Small building blocks shared by the reference model."""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


def rms_norm(x, w, eps, group=None):
    """Qwen4MoeTextRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), optionally per group."""
    shp = x.shape
    if group is not None:
        xg = x.reshape(*shp[:-1], -1, group)
        out = (xg * (1.0 / np.sqrt((xg**2).mean(-1, keepdims=True) + eps))).reshape(shp)
    else:
        out = x * (1.0 / np.sqrt((x**2).mean(-1, keepdims=True) + eps))
    return out * (1.0 + w)


def causal_conv1d(x, w, dilation=1):
    """Depthwise causal conv: out[t] = sum_k w[k] * x[t - (K-1-k)*d]. x [T, C], w [C, K]."""
    T, C = x.shape
    K = w.shape[1]
    out = np.zeros_like(x)
    for k in range(K):
        shift = (K - 1 - k) * dilation
        if shift >= T:
            continue
        out[shift:] += w[None, :, k] * x[: T - shift]
    return out


def rope_cos_sin(positions, rot_dim, theta):
    inv_freq = 1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim))
    freqs = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    # text only: the three M-RoPE components are equal, so this is plain RoPE
    return np.concatenate([np.cos(freqs)] * 2, -1), np.concatenate([np.sin(freqs)] * 2, -1)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    """x [..., D]; cos/sin broadcastable [..., rot]. Rotates only the first rot dims."""
    rot = cos.shape[-1]
    xr = x[..., :rot] * cos + rotate_half(x[..., :rot]) * sin
    return np.concatenate([xr, x[..., rot:]], -1)
