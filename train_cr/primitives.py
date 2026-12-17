"""Differentiable BF16-input, FP32-accumulating primitives and Z2 geometry."""
from __future__ import annotations

import functools

import jax
from jax import lax, nn
import jax.numpy as jnp
import numpy as np

F32, BF16 = jnp.float32, jnp.bfloat16


def _matmul(x, w, bf):
    if bf:
        return jnp.matmul(x.astype(BF16), w.astype(BF16), preferred_element_type=F32)
    return jnp.matmul(x.astype(F32), w.astype(F32), precision=lax.Precision.HIGHEST)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _project(x, w, bf, batched):
    return _matmul(x, w, bf)


def _project_fwd(x, w, bf, batched):
    dtype = BF16 if bf else F32
    operands = x.astype(dtype), w.astype(dtype)
    return _matmul(*operands, bf), operands


def _project_bwd(bf, batched, saved, dy):
    x, w = saved
    dx = _matmul(dy, w.swapaxes(-1, -2), bf)
    if not batched:
        x = x.reshape(-1, x.shape[-1])
        dy = dy.reshape(-1, dy.shape[-1])
    return dx, _matmul(x.swapaxes(-1, -2), dy, bf)


_project.defvjp(_project_fwd, _project_bwd)


def linear(x, w, *, use_bf16=True):
    if w.ndim != 2:
        raise ValueError("linear requires a single projection matrix")
    return _project(x, w, use_bf16, False)


def bmm(a, b, *, use_bf16=True):
    if a.shape[:-2] != b.shape[:-2]:
        raise ValueError("bmm batch dimensions must match")
    return _project(a, b, use_bf16, True)


def _conv(x, w, dilation, bf):
    dtype = BF16 if bf else F32
    return lax.conv_general_dilated(
        x.astype(dtype), w.astype(dtype), (1, 1), "SAME",
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=x.shape[-1] // w.shape[2],
        precision=None if bf else lax.Precision.HIGHEST,
        preferred_element_type=F32,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _conv_core(x, w, dilation, bf):
    return _conv(x, w, dilation, bf)


def _conv_fwd(x, w, dilation, bf):
    dtype = BF16 if bf else F32
    operands = x.astype(dtype), w.astype(dtype)
    return _conv(*operands, dilation, bf), operands


def _conv_bwd(dilation, bf, saved, dy):
    x, w = saved
    kh, kw, ci, cout = w.shape
    groups = x.shape[-1] // ci
    rev = jnp.flip(w, (0, 1)).reshape(kh, kw, ci, groups, cout // groups)
    w_dx = rev.transpose(0, 1, 4, 3, 2).reshape(kh, kw, cout // groups, ci * groups)
    dx = _conv(dy, w_dx, dilation, bf)
    ph, pw = (kh // 2) * dilation, (kw // 2) * dilation
    dw = lax.conv_general_dilated(
        x, dy.astype(x.dtype), (dilation, dilation), ((ph, ph), (pw, pw)),
        dimension_numbers=("CHWN", "IHWO", "HWNC"),
        batch_group_count=groups,
        precision=None if bf else lax.Precision.HIGHEST,
        preferred_element_type=F32,
    )
    return dx, dw


_conv_core.defvjp(_conv_fwd, _conv_bwd)


def conv2d(x, w, *, dilation=1, use_bf16=True):
    if not (w.shape[0] % 2 and w.shape[1] % 2):
        raise ValueError("Only centered odd kernels are supported")
    return _conv_core(x, w, dilation, use_bf16)


def rms(x: jax.Array, scale: jax.Array | None = None, eps: float = 1e-5) -> jax.Array:
    xf = x.astype(F32)
    y = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return y if scale is None else (y * scale.astype(F32))


def z2_weight_linear(w_half: jax.Array) -> jax.Array:
    cin_h = w_half.shape[0] // 2
    w_r = jnp.concatenate([w_half[cin_h:], w_half[:cin_h]], axis=0)
    return jnp.concatenate([w_half, w_r], axis=1)


def z2_weight_conv3x3(w_half: jax.Array) -> jax.Array:
    cin_h = w_half.shape[2] // 2
    w_r = jnp.flip(jnp.concatenate([w_half[:, :, cin_h:, :], w_half[:, :, :cin_h, :]], axis=2), axis=1)
    return jnp.concatenate([w_half, w_r], axis=3)


def sym_weight_dw3x3(w_sym_cols: jax.Array) -> jax.Array:
    return jnp.concatenate([w_sym_cols[:, :1], w_sym_cols[:, 1:2], w_sym_cols[:, :1]], axis=1)


def z2_linear(x: jax.Array, w_half: jax.Array, *, use_bf16: bool = True) -> jax.Array:
    return linear(x, z2_weight_linear(w_half), use_bf16=use_bf16)


def z2_rms(x: jax.Array, scale_half: jax.Array) -> jax.Array:
    return rms(x, jnp.concatenate([scale_half, scale_half], axis=0))


def even_pool_2d(g: jax.Array) -> jax.Array:
    horiz = 0.5 * (g[:, :, :-1, :] + g[:, :, 1:, :])
    mid = 0.5 * (horiz[:, :-1, :, :] + horiz[:, 1:, :, :])
    valid = jnp.concatenate([horiz[:, :1, :, :], mid], axis=1)
    return jnp.concatenate([jnp.zeros_like(g[:, :, :1, :]), valid], axis=2)


@jax.custom_vjp
def smooth_tanh(u: jax.Array) -> jax.Array:
    au = jnp.minimum(jnp.abs(u), 10.0)
    e = jnp.exp(-2.0 * au)
    mag = (1.0 - e) / (1.0 + e)
    return jnp.where(u < 0.0, -mag, mag)


def _smooth_tanh_fwd(u: jax.Array):
    y = smooth_tanh(u)
    return y, y


def _smooth_tanh_bwd(y: jax.Array, dy: jax.Array):
    return (dy * jnp.maximum(0.0, 1.0 - y * y),)


smooth_tanh.defvjp(_smooth_tanh_fwd, _smooth_tanh_bwd)


def sym_sum_576(x: jax.Array) -> jax.Array:
    """0-ULP X-reflection invariant reduction over the 576=32x18 tile axis."""
    v = x.reshape(*x.shape[:-1], 32, 18)
    rows = 0.5 * (jnp.sum(v, axis=-1) + jnp.sum(v[..., ::-1], axis=-1))
    return rows.sum(axis=-1)


def centered_soft_cap(logits, legal_mask, cap, *, zloss_quad: bool = True, zloss_thresh: float = 4.0):
    """Masked centering before soft-cap.

    For the 7-way action head, pass zloss_quad=False and zloss_thresh=6.0 so
    natural WAIT-vs-card logit separation (~+3..+5) is never pulled toward zero.
    """
    n = jnp.maximum(legal_mask.sum(axis=-1, keepdims=True), 1).astype(F32)
    x = jnp.where(legal_mask, logits.astype(F32), 0.)
    if x.shape[-1] == 576:
        mean = sym_sum_576(x)[..., None] / n
    else:
        mean = x.sum(axis=-1, keepdims=True) / n
    centered = jnp.where(legal_mask, x - mean, 0.)
    capped = cap * smooth_tanh(centered / cap)
    penalty = 20. * jnp.square(nn.relu(jnp.abs(centered) - zloss_thresh))
    if zloss_quad:
        penalty = penalty + jnp.square(centered)
    if x.shape[-1] == 576:
        zloss = sym_sum_576(penalty) / n[..., 0]
    else:
        zloss = penalty.sum(axis=-1) / n[..., 0]
    dummy = ~legal_mask.any(axis=-1, keepdims=True) & (jnp.arange(x.shape[-1]) == 0)
    return jnp.where(legal_mask | dummy, capped, -1e9), zloss


def unpack_oracle_u32(oracle_u32: jax.Array) -> jax.Array:
    shifts = jnp.array([0, 8, 16, 24], dtype=jnp.uint32)
    raw = ((oracle_u32[..., None] >> shifts) & jnp.uint32(255)).astype(jnp.int32)
    signed = (raw ^ 128) - 128
    return signed.reshape(*oracle_u32.shape[:-1], 16).astype(F32) * (1.0 / 32.0)


def pack_oracle_f32_to_u32(cf):
    """Host diagnostic encoder. Ties round away from zero, as in C++ lround."""
    cf = np.asarray(cf, dtype=np.float32)
    if cf.shape[-1] != 16 or not np.isfinite(cf).all():
        raise ValueError("Expected 16 finite channels")
    q = np.sign(cf) * np.floor(np.minimum(np.abs(cf), 4.) * 32. + .5)
    u = (q.clip(-127, 127).astype(np.int32) & 255).astype(np.uint32).reshape(*cf.shape[:-1], 4, 4)
    return u[..., 0] | (u[..., 1] << 8) | (u[..., 2] << 16) | (u[..., 3] << 24)


def mha(q: jax.Array, k: jax.Array, v: jax.Array, kv_valid: jax.Array, n_heads: int, bias=None, *, use_bf16: bool = True):
    B, Tq, D = q.shape
    Tk = k.shape[1]
    dh = D // n_heads
    qh = q.reshape(B, Tq, n_heads, dh).transpose(0, 2, 1, 3)
    kh = k.reshape(B, Tk, n_heads, dh).transpose(0, 2, 1, 3)
    vh = v.reshape(B, Tk, n_heads, dh).transpose(0, 2, 1, 3)
    logits = bmm(qh, kh.swapaxes(-1, -2), use_bf16=use_bf16) * (dh ** -0.5)
    if bias is not None:
        logits = logits + bias
    logits = jnp.where(kv_valid[:, None, None, :], logits, -1e9)
    prob = nn.softmax(logits, axis=-1)
    out = bmm(prob, vh, use_bf16=use_bf16)
    return out.transpose(0, 2, 1, 3).reshape(B, Tq, D)


def pair12(xy0, ok0, xy20, ok20, edge):
    """Isotropic pair channels, including an exact integer four-tile test."""
    pos = jnp.where(ok0[..., None], xy0, 0.).astype(F32)
    future = jnp.where(ok20[..., None], xy20, 0.).astype(F32)
    m0 = ok0[:, :, None] & ok0[:, None, :]
    m20 = m0 & ok20[:, :, None] & ok20[:, None, :]
    diff = (pos[:, :, None] - pos[:, None, :]) / 32.
    d2 = jnp.sum(diff * diff, axis=-1)
    d0 = jnp.sqrt(d2 + 1e-6)
    future_diff = (future[:, :, None] - future[:, None, :]) / 32.
    d2f = jnp.sum(future_diff * future_diff, axis=-1)
    d20 = jnp.sqrt(d2f + 1e-6)
    x = pos[..., 0]
    same_lane = jnp.tanh((4. / 81.) * x[:, :, None] * x[:, None, :])
    tgt = (edge[:, :, None] == jnp.arange(pos.shape[1])[None, None, :]) & m0
    mm = jnp.rint(pos * 1000.).astype(jnp.int32)
    delta = mm[:, :, None] - mm[:, None, :]
    close = jnp.sum(delta * delta, axis=-1) < 16_000_000
    return jnp.stack([
        d0 * m0, d20 * m20, (d0 - d20) * m20, jnp.abs(diff[..., 0]) * m0,
        diff[..., 1] * m0, same_lane * m0, -jnp.minimum(16. * d2, 4.) * m0,
        -jnp.minimum(16. * d2f, 4.) * m20, tgt, tgt.swapaxes(-1, -2), close & m0, m0,
    ], axis=-1)
