"""Privileged dual-view Critic. Four-lane context costs O(tokens)."""
from __future__ import annotations

import math

import jax
from jax import lax, nn
import jax.numpy as jnp
import numpy as np

from .config import CFG, ModelConfig
from .primitives import F32, bmm, linear, mha, pair12, rms

_HL_CENTERS = np.linspace(-1.5, 1.5, 51, dtype=np.float32)

_CRIT_ROLE_GROUP_NP = np.array(
    [0] + [1]*4 + [2] + [3]*3 + [4]*2 + [5]*4 + [6]
    + [7, 7, 8, 9, 9, 10] + [11]*42
    + [12]*4 + [13]*4 + [14]*4 + [15] + [16]*3,
    dtype=np.int32,
)
assert len(_CRIT_ROLE_GROUP_NP) == 80


def init_critic(cfg: ModelConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    p: dict[str, np.ndarray] = {}

    def add(k: str, *shape: int, scale: float = 1.0):
        fan = math.prod(shape[:-1]) if len(shape) >= 2 else shape[0]
        p[k] = (rng.standard_normal(shape) * (scale / math.sqrt(max(fan, 1)))).astype(np.float32)

    def ones(k: str, *shape: int):
        p[k] = np.ones(shape, dtype=np.float32)

    dc = cfg.crit_d
    bw = cfg.crit_bro_w
    add("0_input/ids", 2048, 64, scale=4.0)
    add("0_input/tok_in", 192, dc)
    add("0_input/role_emb", 17, dc, scale=0.25)

    if cfg.crit_mode == "pair12":
        add("1_enc/pair_w", 12, cfg.crit_layers * cfg.crit_heads, scale=1.2)

    for i in range(cfg.crit_layers):
        k = f"1_enc/{i}"
        ones(k + "/n1", dc)
        add(k + "/qkv", dc, 3 * dc)
        add(k + "/o", dc, dc, scale=0.5)
        ones(k + "/n2", dc)
        add(k + "/gate_up", dc, 2 * cfg.crit_ff)
        add(k + "/down", cfg.crit_ff, dc, scale=0.5)
    if cfg.crit_mode == "duallane":
        # Shared lane projection, applied once before attention.
        ones("1_enc/lane_n", dc)
        add("1_enc/lane_proj", 4 * dc, dc, scale=0.8)
    ones("1_enc/final_n", dc)

    stem_in = (6 * dc) if cfg.crit_mode == "duallane" else (2 * dc)
    add("2_bro/stem", stem_in, bw)
    for i in range(cfg.crit_bro_blocks):
        k = f"2_bro/{i}"
        ones(k + "/n1", bw)
        add(k + "/w1", bw, bw)
        ones(k + "/n2", bw)
        add(k + "/w2", bw, bw, scale=0.5)
    ones("2_bro/final_n", bw)
    add("3_out/heads", bw, 105, scale=0.25)
    return p



def compute_wdl_prior_logits(v_eff, draw_rate=.015):
    """L, D, W logits. Normalize the smaller tail once to make sign flips exact."""
    v = lax.stop_gradient(jnp.asarray(v_eff, F32))
    d0 = lax.stop_gradient(jnp.asarray(draw_rate, F32))
    small = jnp.clip(.5 * (1. - jnp.abs(v)), 1e-4, .5)
    d = jnp.clip(d0, 1e-4, 1.9 * small)
    lo, hi = small - .5 * d, 1. - small - .5 * d
    return jnp.log(jnp.stack((jnp.where(v < 0, hi, lo), d, jnp.where(v < 0, lo, hi)), axis=-1))


def _lane_order(x, xy, ok, valid, tok, ids):
    """Keep the same FP32 reduction order after a physical tower permutation.

    Under reflection, non-tower X and left-minus-right tower data change sign.
    Use the first nonzero such scalar to orient each view. The permutation is
    fixed and affects only the two identical-role pairs. In exact arithmetic
    the DualLane result is independent of this choice. No features are added.
    """
    sx = jnp.where(ok, xy[..., 0], 0.)
    tw = tok[:, 16:22]
    tid = ids[:, 16:22].astype(F32)
    delta = jnp.concatenate((
        sx[:, :16], sx[:, 22:],
        tid[:, 0:1] - tid[:, 1:2], tid[:, 3:4] - tid[:, 4:5],
        tw[:, 0] - tw[:, 1], tw[:, 3] - tw[:, 4],
    ), axis=1)
    ix = jnp.arange(delta.shape[-1])
    pos = jnp.min(jnp.where(delta > 0, ix, delta.shape[-1]), axis=-1)
    neg = jnp.min(jnp.where(delta < 0, ix, delta.shape[-1]), axis=-1)
    flip = pos < neg

    def reorder(a):
        tw = a[:, 16:22]
        rev = jnp.concatenate((tw[:, 1::-1], tw[:, 2:3], tw[:, 4:2:-1], tw[:, 5:6]), axis=1)
        selector = flip.reshape((-1,) + (1,) * (a.ndim - 1))
        return jnp.concatenate((a[:, :16], jnp.where(selector, rev, tw), a[:, 22:]), axis=1)

    xy = jnp.stack([jnp.where(flip[:, None], -sx, sx), xy[..., 1]], axis=-1)
    return reorder(x), reorder(xy), reorder(ok), reorder(valid)


def _crit_duallane_weights(xy_c: jax.Array, ok: jax.Array):
    """Exact 0-ULP X-mirror equivariant 4-quadrant soft lane weights [N2, 80]."""
    xc = xy_c[..., 0].astype(F32)
    yf = xy_c[..., 1].astype(F32)
    m = (ok & (jnp.abs(xc) <= 9.01) & (yf >= -0.01) & (yf <= 32.01)).astype(F32)
    w_l = nn.sigmoid(-0.8 * xc) * m
    w_r = nn.sigmoid(+0.8 * xc) * m
    v_own = nn.sigmoid(0.5 * (16.0 - yf))
    v_opp = nn.sigmoid(0.5 * (yf - 16.0))
    return w_l, w_r, w_l * v_own, w_r * v_own, w_l * v_opp, w_r * v_opp


def critic_forward(
    p: dict[str, jax.Array],
    pair_o: tuple[jax.Array, ...],
    cfg: ModelConfig = CFG,
    *,
    use_bf16: bool | None = None,
):
    bf = cfg.bf16_act if use_bf16 is None else use_bf16
    tok, ids, valid, xy0, ok0, xy20, ok20, edge, z_eff_ab, b_t_ab, draw_rate = pair_o
    B = tok.shape[0]
    # Defense in depth for manually constructed decoded pairs.
    tok = tok.at[:, :, 76, 30].set(0.)
    draw_rate = lax.stop_gradient(draw_rate)

    z_p = lax.stop_gradient(z_eff_ab.astype(F32))
    b_t = lax.stop_gradient(b_t_ab.astype(F32))
    v_p = jnp.tanh(0.5 * z_p)
    learn = 1.0 - v_p * v_p
    s_t = 1.0 + jnp.abs(b_t)

    pf_a = jnp.stack([z_p, v_p, learn, b_t, s_t], axis=-1)
    pf_b = jnp.stack([-z_p, -v_p, learn, -b_t, s_t], axis=-1)
    tok_f = tok.astype(F32).at[:, :, 76, 24:29].set(jnp.stack([pf_a, pf_b], axis=1))

    N2 = 2 * B
    role_e = jnp.asarray(p["0_input/role_emb"])[jnp.asarray(_CRIT_ROLE_GROUP_NP)]
    x = linear(
        jnp.concatenate([tok_f.reshape(N2, cfg.crit_n_tok, 128), jnp.asarray(p["0_input/ids"]).at[ids.reshape(N2, cfg.crit_n_tok)].get(mode="fill")], axis=-1),
        p["0_input/tok_in"],
        use_bf16=bf,
    ) + role_e[None, :, :]
    vm = valid.reshape(N2, cfg.crit_n_tok)
    x = jnp.where(vm[..., None], x, 0.0)

    xy0_f = xy0.reshape(N2, cfg.crit_n_tok, 2)
    ok0_f = (valid & ok0).reshape(N2, cfg.crit_n_tok)
    xy20_f = xy20.reshape(N2, cfg.crit_n_tok, 2)
    ok20_f = (valid & ok20).reshape(N2, cfg.crit_n_tok)
    edge_f = edge.reshape(N2, cfg.crit_n_tok)

    if cfg.crit_mode == "pair12":
        p12 = pair12(xy0_f, ok0_f, xy20_f, ok20_f, edge_f)
        pb_all = linear(p12, p["1_enc/pair_w"], use_bf16=bf).reshape(N2, cfg.crit_n_tok, cfg.crit_n_tok, cfg.crit_layers, cfg.crit_heads)
        pb_all = pb_all.transpose(3, 0, 4, 1, 2)
    else:
        pb_all = None
        x, xy0_f, ok0_f, vm = _lane_order(
            x, xy0_f, ok0_f, vm, tok_f.reshape(N2, 80, 128), ids.reshape(N2, 80),
        )
        w0_l, w0_r, q0_ol, q0_or, q0_pl, q0_pr = _crit_duallane_weights(xy0_f, ok0_f)
        # Q_all: [N2, 4, 80] = (own_L, own_R, opp_L, opp_R)
        Q_all = jnp.stack([q0_ol, q0_or, q0_pl, q0_pr], axis=1)
        Q_norm = Q_all / (jnp.sum(Q_all, axis=-1, keepdims=True) + 1.0)
        w0_l3, w0_r3 = w0_l[..., None], w0_r[..., None]
        sp_m0 = (w0_l3 + w0_r3) > 1e-4
        # Inject context once. The self-attention layers remain quadratic.
        xn = rms(x, p["1_enc/lane_n"])
        q_ctx = bmm(Q_norm, xn, use_bf16=bf)  # [N2, 4, dc]
        c_ol, c_or, c_pl, c_pr = q_ctx[:, 0:1], q_ctx[:, 1:2], q_ctx[:, 2:3], q_ctx[:, 3:4]
        same_own = jnp.where(sp_m0, w0_l3 * c_ol + w0_r3 * c_or, 0.5 * (c_ol + c_or))
        cross_own = jnp.where(sp_m0, w0_l3 * c_or + w0_r3 * c_ol, jnp.abs(c_ol - c_or))
        same_opp = jnp.where(sp_m0, w0_l3 * c_pl + w0_r3 * c_pr, 0.5 * (c_pl + c_pr))
        cross_opp = jnp.where(sp_m0, w0_l3 * c_pr + w0_r3 * c_pl, jnp.abs(c_pl - c_pr))
        x = x + 0.5 * linear(jnp.concatenate([same_own, cross_own, same_opp, cross_opp], axis=-1), p["1_enc/lane_proj"], use_bf16=bf)
        x = jnp.where(vm[..., None], x, 0.0)

    for i in range(cfg.crit_layers):
        k = f"1_enc/{i}"
        q, kk, vv = jnp.split(linear(rms(x, p[k + "/n1"]), p[k + "/qkv"], use_bf16=bf), 3, axis=-1)
        bias_i = pb_all[i] if pb_all is not None else None
        x = x + 0.5 * linear(mha(q, kk, vv, vm, cfg.crit_heads, bias_i, use_bf16=bf), p[k + "/o"], use_bf16=bf)
        g1, u1 = jnp.split(linear(rms(x, p[k + "/n2"]), p[k + "/gate_up"], use_bf16=bf), 2, axis=-1)
        x = x + 0.5 * linear(nn.silu(g1) * u1, p[k + "/down"], use_bf16=bf)
        x = jnp.where(vm[..., None], x, 0.0)

    x = rms(x, p["1_enc/final_n"])
    pooled = jnp.sum(x, axis=1) / jnp.maximum(jnp.sum(vm, axis=1, keepdims=True), 1.0)
    if cfg.crit_mode == "duallane":
        g_q = bmm(Q_norm[:, :4], x, use_bf16=bf)  # [N2, 4, dc]
        g_ol, g_or, g_pl, g_pr = g_q[:, 0], g_q[:, 1], g_q[:, 2], g_q[:, 3]
        stem_in = jnp.concatenate([
            x[:, 0], pooled,
            0.5 * (g_ol + g_or), jnp.abs(g_ol - g_or),
            0.5 * (g_pl + g_pr), jnp.abs(g_pl - g_pr),
        ], axis=-1)
    else:
        stem_in = jnp.concatenate([x[:, 0], pooled], axis=-1)

    h = linear(stem_in, p["2_bro/stem"], use_bf16=bf)
    for i in range(cfg.crit_bro_blocks):
        k = f"2_bro/{i}"
        r = nn.silu(linear(rms(h, p[k + "/n1"]), p[k + "/w1"], use_bf16=bf))
        h = h + 0.5 * linear(nn.silu(rms(r, p[k + "/n2"])), p[k + "/w2"], use_bf16=bf)
    raw = linear(rms(h, p["2_bro/final_n"]), p["3_out/heads"], use_bf16=bf).reshape(B, 2, 105)
    l_long, l_short, l_wdl = jnp.split(raw, (51, 102), axis=-1)
    hl_long = 0.5 * (l_long[:, 0] + l_long[:, 1, ::-1])
    hl_short = 0.5 * (l_short[:, 0] + l_short[:, 1, ::-1])
    wdl_delta = 0.5 * (l_wdl[:, 0] + l_wdl[:, 1, ::-1])
    val_wdl = wdl_delta + compute_wdl_prior_logits(v_p, draw_rate)
    return hl_long, hl_short, val_wdl, b_t, s_t


def critic_vtot_onchip(pc: dict[str, jax.Array], pair_o: tuple[jax.Array, ...], cfg: ModelConfig = CFG) -> jax.Array:
    """Restore total V using the causal baseline for this logical pair."""
    hl_long, _, _, b_t, s_t = critic_forward(pc, pair_o, cfg)
    probs = nn.softmax(hl_long.astype(F32), axis=-1)
    ev = jnp.sum(probs * jnp.asarray(_HL_CENTERS)[None, :], axis=-1)
    return jnp.clip(b_t + s_t * ev, -1.0, 1.0)
