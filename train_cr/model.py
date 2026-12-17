"""CR-Clean Apex T=1 public policy with unified 7-way action head and Z2 equivariance."""
from __future__ import annotations

import math
from typing import Any

import jax
from jax import lax, nn
import jax.numpy as jnp
import numpy as np

from .config import CFG, N_ECON, N_TVAL, ModelConfig
from .contracts import EVEN_OK
from .primitives import (
    F32, bmm, centered_soft_cap, conv2d, even_pool_2d, linear, mha, pair12,
    rms, smooth_tanh, sym_sum_576, sym_weight_dw3x3, unpack_oracle_u32,
    z2_linear, z2_rms, z2_weight_conv3x3,
)

AUX_KEYS = frozenset(("2_grid/aux_spatial_half", "4_heads/aux_val", "4_heads/aux_belief"))
WAIT_BIAS_INIT = 2.75


def _make_static_geo() -> np.ndarray:
    rows = np.arange(32, dtype=np.float32)[:, None]
    cols = np.arange(18, dtype=np.float32)[None, :]
    xc = (cols + 0.5) - 9.0
    y = (rows + 0.5) / 32.0
    x_abs = np.abs(xc) / 9.0
    dx_p = (np.abs(xc) - 5.5) / 32.0
    d_own_p = np.sqrt(dx_p ** 2 + ((rows + 0.5 - 6.5) / 32.0) ** 2)
    d_opp_p = np.sqrt(dx_p ** 2 + ((rows + 0.5 - 25.5) / 32.0) ** 2)
    d_own_k = np.sqrt((xc / 32.0) ** 2 + ((rows + 0.5 - 3.0) / 32.0) ** 2)
    d_opp_k = np.sqrt((xc / 32.0) ** 2 + ((rows + 0.5 - 29.0) / 32.0) ** 2)
    is_river = (((rows == 15) | (rows == 16)) & (cols != 3) & (cols != 14)).astype(np.float32)
    is_bridge = (((rows == 15) | (rows == 16)) & ((cols == 3) | (cols == 14))).astype(np.float32)
    own_half = (rows < 15).astype(np.float32)
    opp_half = (rows > 16).astype(np.float32)
    return np.stack([
        np.broadcast_to(y, (32, 18)),
        np.broadcast_to(1.0 - y, (32, 18)),
        np.broadcast_to(x_abs, (32, 18)),
        np.broadcast_to(x_abs ** 2, (32, 18)),
        d_own_p, d_opp_p, d_own_k, d_opp_k,
        is_river, is_bridge,
        np.broadcast_to(own_half, (32, 18)),
        np.broadcast_to(opp_half, (32, 18)),
    ], axis=-1).astype(np.float32)


_STATIC_GEO_NP = _make_static_geo()
_SX_CENTERS_C = np.arange(18, dtype=np.float32) - 8.5
_CY_CENTERS = np.arange(16, dtype=np.float32) * 2.0 + 1.0

ALPHA_PHYS_INIT = np.array([
    [0.4, 0.8, 0.4, 0.0, -1.0, 0.0, 1.2, 0.6, 1.0, 0.0, 0.0, -1.5, 0.4, 0.0, 0.0, 0.0],
    [6.0, 6.0, 5.0, -3.5, 1.5, 2.5, 3.5, 1.5, 2.5, 3.5, 4.5, -2.0, 0.0, -3.5, 0.0, 0.0],
], dtype=np.float32)


def count_params(p: dict[str, Any]) -> dict[str, int]:
    res: dict[str, int] = {}
    for k, v in p.items():
        pref = k.split("/")[0]
        res[pref] = res.get(pref, 0) + int(np.prod(v.shape))
    res["TOTAL"] = sum(res.values())
    return res


def _actor_parameters(cfg: ModelConfig, rng: np.random.Generator | None):
    p: dict[str, Any] = {}

    def add(k: str, *shape: int, scale: float = 1.0):
        if rng is None:
            p[k] = shape
            return
        fan = math.prod(shape[:-1]) if len(shape) >= 2 else shape[0]
        p[k] = (rng.standard_normal(shape) * (scale / math.sqrt(max(fan, 1)))).astype(np.float32)

    def ones(k: str, *shape: int):
        p[k] = shape if rng is None else np.ones(shape, dtype=np.float32)

    def zeros(k: str, *shape: int):
        p[k] = shape if rng is None else np.zeros(shape, dtype=np.float32)

    add("0_input/ids", 2048, 64, scale=4.0)
    add("0_input/ent_in", 192, cfg.d_ent)
    add("0_input/dec_in", 192, cfg.d_plan)
    add("0_input/dec_slots", cfg.n_dec, cfg.d_plan, scale=0.35)
    add("0_input/rec_in", 192, cfg.d_ent)

    add("1_entity/pair_w", 12, cfg.ent_layers * cfg.ent_heads, scale=0.5)
    for i in range(cfg.ent_layers):
        k = f"1_entity/{i}"
        ones(k + "/n1", cfg.d_ent)
        add(k + "/qkv", cfg.d_ent, 3 * cfg.d_ent)
        add(k + "/o", cfg.d_ent, cfg.d_ent, scale=0.5)
        ones(k + "/n2", cfg.d_ent)
        add(k + "/gate_up", cfg.d_ent, 2 * cfg.ent_ff)
        add(k + "/down", cfg.ent_ff, cfg.d_ent, scale=0.5)
    ones("1_entity/final_n", cfg.d_ent)

    cg = cfg.grid_c
    ch = cg // 2
    add("2_grid/geo_in_half", 2 * (2 * 12), ch, scale=0.5)
    add("2_grid/aux_dec_send", cfg.d_plan, ch, scale=0.5)
    add("2_grid/aux_rec_send", cfg.d_ent, ch, scale=0.5)
    add("2_grid/aux_dec_get", ch, cfg.d_plan, scale=0.5)
    add("2_grid/aux_rec_get", ch, cfg.d_ent, scale=0.5)
    for ex in range(2):
        add(f"2_grid/ex{ex}_send", cfg.d_ent, ch)
        add(f"2_grid/ex{ex}_send20", cfg.d_ent, ch)
        add(f"2_grid/ex{ex}_get", ch, cfg.d_ent, scale=0.5)
        for bi in range(cfg.grid_blocks_per_ex):
            bk = f"2_grid/ex{ex}_b{bi}"
            ones(bk + "/n1_half", ch)
            add(bk + "/conv_half", 3, 3, cg, ch, scale=0.5)
            ones(bk + "/n2_half", ch)
            ff_h = (cg * cfg.grid_ff_mult) // 2
            add(bk + "/gate_half", cg, ff_h)
            add(bk + "/up_half", cg, ff_h)
            add(bk + "/down_half", 2 * ff_h, ch, scale=0.5)
        ones(f"2_grid/ex{ex}_lb_n_half", ch)
        add(f"2_grid/ex{ex}_lb_v4_same", 4, 4, scale=0.5)
        add(f"2_grid/ex{ex}_lb_v4_opp", 4, 4, scale=0.5)
        add(f"2_grid/ex{ex}_lb_own_half", cg, ch, scale=0.35)
        add(f"2_grid/ex{ex}_lb_opp_half", cg, ch, scale=0.35)
        add(f"2_grid/ex{ex}_lb_row_half", cg, ch, scale=0.35)
    ones("2_grid/final_n_half", ch)
    add("2_grid/coarse_proj", cg, cfg.d_ent)
    if rng is None:
        p["2_grid/up_half"] = (cg, 2 * cfg.c_tile)
    else:
        base = rng.standard_normal((cg, cfg.c_tile)) * (1.0 / math.sqrt(cg))
        n0, n1 = rng.standard_normal((2, cg, cfg.c_tile)) * (0.05 / math.sqrt(cg))
        p["2_grid/up_half"] = np.concatenate((base + n0, base + n1), axis=1).astype(np.float32)
    add("2_grid/aux_spatial_half", cg, 4, scale=0.25)

    add("3_plan/mem_kv", cfg.d_ent, 2 * cfg.d_plan)
    for i in range(cfg.plan_layers):
        k = f"3_plan/{i}"
        ones(k + "/n1", cfg.d_plan)
        add(k + "/sqkv", cfg.d_plan, 3 * cfg.d_plan)
        add(k + "/so", cfg.d_plan, cfg.d_plan, scale=0.5)
        ones(k + "/n2", cfg.d_plan)
        add(k + "/cq", cfg.d_plan, cfg.d_plan)
        add(k + "/co", cfg.d_plan, cfg.d_plan, scale=0.5)
        ones(k + "/n3", cfg.d_plan)
        add(k + "/gate_up", cfg.d_plan, 2 * cfg.plan_ff)
        add(k + "/down", cfg.plan_ff, cfg.d_plan, scale=0.5)
    ones("3_plan/final_n", cfg.d_plan)

    ct = cfg.c_tile
    if cfg.use_fine_sym_dw:
        add("4_heads/fine_sym_dw", 3, 2, 1, ct, scale=0.5)
    add("4_heads/tile_film", cfg.d_plan, 3 * ct, scale=0.4)
    add("4_heads/tile_local", ct, ct)
    add("4_heads/cf_proj", 2, cfg.c_cf, ct, scale=0.5)
    p["4_heads/alpha_phys"] = ALPHA_PHYS_INIT.shape if rng is None else ALPHA_PHYS_INIT.copy()
    zeros("4_heads/home_half", 32, 9)

    # Unified 7-way action head [WAIT, hand0..3, abil0..1]
    add("4_heads/opt_u_proj", ct, cfg.d_plan, scale=0.5)
    add("4_heads/opt_cf_proj", 2, 2 * cfg.c_cf, cfg.d_plan, scale=0.5)
    add("4_heads/opt_tval_proj", 2, N_TVAL, cfg.d_plan, scale=0.5)
    add("4_heads/econ_proj", N_ECON, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w1", 3 * cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w2", cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/act_compare", 2 * cfg.d_plan, cfg.d_plan)
    add("4_heads/act_out", cfg.d_plan, 1, scale=0.25)
    p["4_heads/wait_bias"] = (1,) if rng is None else np.array([WAIT_BIAS_INIT], dtype=np.float32)

    add("4_heads/aux_val", cfg.d_plan, 54, scale=0.25)
    add("4_heads/aux_belief", cfg.d_plan, 288, scale=0.25)
    return p


def init_actor(cfg: ModelConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    if rng is None:
        raise ValueError("Supply an explicit RNG")
    return _actor_parameters(cfg, rng)


def actor_shapes(cfg: ModelConfig = CFG, training: bool = False) -> dict[str, tuple[int, ...]]:
    return {k: shape for k, shape in _actor_parameters(cfg, None).items()
            if training or k not in AUX_KEYS}


def _make_z2_splat(xy_c: jax.Array, ok: jax.Array) -> tuple[jax.Array, jax.Array]:
    xc = xy_c[..., 0].astype(F32)
    yf = xy_c[..., 1].astype(F32)
    on_board = ok & (jnp.abs(xc) <= 9.01) & (yf >= -0.01) & (yf <= 32.01)
    wx = nn.relu(1.0 - jnp.abs(xc[:, :, None] - jnp.asarray(_SX_CENTERS_C)[None, None, :]) / 1.5)
    wy = nn.relu(1.0 - jnp.abs(yf[:, :, None] - jnp.asarray(_CY_CENTERS)[None, None, :]) / 2.0)
    w2d = (wy[:, :, :, None] * wx[:, :, None, :]) * on_board[:, :, None, None].astype(F32)
    w2d = w2d / jnp.maximum(jnp.sum(w2d, axis=(2, 3), keepdims=True), 1e-4)
    w2d = w2d.reshape(xy_c.shape[0], xy_c.shape[1], 16, 9, 2)
    w_l = w2d[..., 0].reshape(xy_c.shape[0], xy_c.shape[1], 144).swapaxes(1, 2)
    w_r = w2d[..., 1].reshape(xy_c.shape[0], xy_c.shape[1], 144).swapaxes(1, 2)
    return w_l, w_r


def _z2_lane_broadcast_fast(b_hw: jax.Array, p: dict[str, jax.Array], ex: int, bf: bool) -> jax.Array:
    B, H, W, cg = b_hw.shape
    ch = cg // 2

    def project(x, path):
        swapped = jnp.concatenate([x[..., ch:], x[..., :ch]], axis=-1)
        both = jnp.stack([x, swapped], axis=-2)
        return linear(both, p[f"2_grid/ex{ex}_lb_{path}_half"], use_bf16=bf).reshape(x.shape)

    left, right = jnp.split(b_hw, 2, axis=-1)
    m2 = 0.5 * (jnp.mean(left * left, axis=-1, keepdims=True)
                + jnp.mean(right * right, axis=-1, keepdims=True))
    scale = p[f"2_grid/ex{ex}_lb_n_half"]
    h = b_hw * lax.rsqrt(m2 + 1.e-5) * jnp.concatenate([scale, scale])
    bands = jnp.mean(h.reshape(B, 4, 4, W, cg), axis=2)
    bands_flip = jnp.concatenate([bands[:, :, ::-1, ch:], bands[:, :, ::-1, :ch]], axis=-1)
    b_same = project(bands, "own")
    b_opp = project(bands_flip, "opp")
    w_s = p[f"2_grid/ex{ex}_lb_v4_same"].astype(F32)
    w_o = p[f"2_grid/ex{ex}_lb_v4_opp"].astype(F32)
    m_same = jnp.sum(b_same[:, :, None, :, :] * w_s[None, :, :, None, None], axis=1)
    m_opp = jnp.sum(b_opp[:, :, None, :, :] * w_o[None, :, :, None, None], axis=1)
    c_add = jnp.broadcast_to((m_same + m_opp)[:, :, None, :, :], (B, 4, 4, W, cg)).reshape(B, H, W, cg)
    row_m = jnp.mean(0.5 * (h + h[:, :, ::-1]), axis=2, keepdims=True)
    r_add = project(row_m, "row")
    return b_hw + 0.30 * (c_add + r_add)


def _economy_features(dec_tok: jax.Array, dec_valid: jax.Array, avail: jax.Array) -> jax.Array:
    """20 public, Z2-invariant economy and hand-cost features for WAIT vs PLAY."""
    g = dec_tok[:, 0, :64].astype(F32)
    h = dec_tok[:, 1:5, :64].astype(F32)
    hv = dec_valid[:, 1:5]
    c_avail = avail[:, :4]
    free_elx = g[:, 5]
    hc = h[:, :, 0]
    min_avail = jnp.where(c_avail.any(axis=-1), jnp.min(jnp.where(c_avail, hc, 1.0), axis=-1), 0.0)
    max_hand = jnp.where(hv.any(axis=-1), jnp.max(jnp.where(hv, hc, 0.0), axis=-1), 0.0)
    unaff = hv & (h[:, :, 4] > 0.0)
    has_unaff = unaff.any(axis=-1).astype(F32)
    min_def = jnp.where(unaff.any(axis=-1), jnp.min(jnp.where(unaff, h[:, :, 4], 1.0), axis=-1), 0.0)
    log_n = jnp.log(jnp.maximum(avail.sum(axis=-1).astype(F32), 1.0)) / math.log(6.0)
    return jnp.stack([
        g[:, 4], free_elx, g[:, 6], g[:, 1], g[:, 2], g[:, 3],
        g[:, 8], g[:, 11], g[:, 60], g[:, 61], g[:, 62], g[:, 63],
        free_elx * free_elx,
        nn.relu(free_elx - 0.85) / 0.15,
        nn.relu(free_elx - 0.95) / 0.05,
        min_avail, max_hand, has_unaff, min_def, log_n,
    ], axis=-1)


def _tile_value_summary(tile_raw: jax.Array, tile_logits: jax.Array, mask: jax.Array) -> jax.Array:
    """4 Z2-invariant per-card placement quality scalars [B, 4, 4] (detached)."""
    raw = lax.stop_gradient(tile_raw.astype(F32))
    logits = lax.stop_gradient(tile_logits.astype(F32))
    has = mask.any(axis=-1)
    n = jnp.maximum(sym_sum_576(mask.astype(F32)), 1.0)
    t_max = jnp.where(has, jnp.max(jnp.where(mask, raw, -1e9), axis=-1), 0.0)
    shifted = jnp.where(mask, raw - t_max[..., None], -1e9)
    lse = jnp.where(has, t_max + jnp.log(jnp.maximum(sym_sum_576(jnp.where(mask, jnp.exp(shifted), 0.0)), 1e-8)), 0.0)
    t_lse_excess = jnp.where(has, lse - jnp.log(n), 0.0)
    t_mean = jnp.where(has, sym_sum_576(jnp.where(mask, raw, 0.0)) / n, 0.0)
    l_max = jnp.where(has, jnp.max(jnp.where(mask, logits, -1e9), axis=-1), 0.0)
    l_exp = jnp.where(mask, jnp.exp(logits - l_max[..., None]), 0.0)
    l_sum = jnp.maximum(sym_sum_576(l_exp), 1e-8)
    p = l_exp / l_sum[..., None]
    lp = jnp.where(mask, (logits - l_max[..., None]) - jnp.log(l_sum)[..., None], 0.0)
    ent = -sym_sum_576(jnp.where(mask, p * lp, 0.0))
    t_ent = jnp.where(n > 1.5, ent / jnp.log(jnp.maximum(n, 2.0)), 0.0)
    return jnp.stack([
        jnp.clip(t_max / 8.0, -2.0, 2.0),
        jnp.clip(t_lse_excess / 8.0, -2.0, 2.0),
        jnp.clip(t_mean / 8.0, -2.0, 2.0),
        jnp.clip(t_ent, 0.0, 1.0),
    ], axis=-1)


def apply_eval_temp_jax(act_logits: jax.Array, avail: jax.Array, temp_opt) -> jax.Array:
    """Sharpen conditional option choice by temp_opt while keeping P(WAIT) strictly T=1."""
    if isinstance(temp_opt, (int, float)) and temp_opt == 1.0:
        return act_logits
    z = act_logits.astype(F32)
    t = jnp.asarray(temp_opt, F32)
    if t.ndim > 0:
        t = t[..., None]
    opt_z = jnp.where(avail, z[..., 1:], -1e9)
    has = avail.any(axis=-1, keepdims=True)
    lse_1 = jax.scipy.special.logsumexp(opt_z, axis=-1, keepdims=True)
    opt_s = jnp.where(avail, opt_z / t, -1e9)
    lse_s = jax.scipy.special.logsumexp(opt_s, axis=-1, keepdims=True)
    shifted = jnp.where(avail & has, opt_s - lse_s + lse_1, -1e9)
    return jnp.concatenate([z[..., :1], shifted], axis=-1)


def actor_forward(
    p: dict[str, jax.Array],
    o: tuple[jax.Array, ...],
    cfg: ModelConfig = CFG,
    *,
    use_bf16: bool | None = None,
    training: bool = True,
    tile_shift_test: jax.Array | None = None,
    deployment_rows: int | None = None,
    spatial_probe: bool = False,
):
    bf = cfg.bf16_act if use_bf16 is None else use_bf16
    (
        ent_tok, ent_ids, ent_valid, ent_xy0, ent_ok0, ent_xy20, ent_ok20, ent_edge,
        dec_tok, dec_ids, dec_valid,
        rec_tok, rec_ids, rec_valid,
        aux_xy, aux_ok,
        oracle_u32, legal_tile, legal_opt, hand_even, hand_is_spell,
    ) = o

    B = ent_tok.shape[0]
    cg = cfg.grid_c
    ch = cg // 2
    if deployment_rows is not None and (training or B != 1 or deployment_rows != 16):
        raise ValueError("prefix projection is only valid for a single public seat")

    def entity_linear(x, w):
        if deployment_rows is None:
            return linear(x, w, use_bf16=bf)
        live = linear(x[:, :deployment_rows], w, use_bf16=bf)
        return jnp.pad(live, ((0, 0), (0, x.shape[1] - deployment_rows), (0, 0)))

    even_ok = jnp.asarray(EVEN_OK)[None, None, :]
    legal_tile = legal_tile & (~hand_even[..., None] | even_ok)
    mask = legal_tile & legal_opt[:, :4, None]

    cf = unpack_oracle_u32(oracle_u32) * mask[..., None].astype(F32)

    id_tab = jnp.asarray(p["0_input/ids"])
    x_ent = linear(jnp.concatenate([ent_tok.astype(F32), id_tab.at[ent_ids].get(mode="fill")], axis=-1), p["0_input/ent_in"], use_bf16=bf)
    x_ent = jnp.where(ent_valid[..., None], x_ent, 0.0)
    z_dec = linear(jnp.concatenate([dec_tok.astype(F32), id_tab.at[dec_ids].get(mode="fill")], axis=-1), p["0_input/dec_in"], use_bf16=bf) + p["0_input/dec_slots"]
    z_dec = jnp.where(dec_valid[..., None], z_dec, 0.0)
    x_rec = linear(jnp.concatenate([rec_tok.astype(F32), id_tab.at[rec_ids].get(mode="fill")], axis=-1), p["0_input/rec_in"], use_bf16=bf)
    x_rec = jnp.where(rec_valid[..., None], x_rec, 0.0)

    geo = jnp.asarray(_STATIC_GEO_NP).reshape(16, 2, 9, 2, 12).transpose(0, 2, 3, 1, 4).reshape(1, 144, 48)
    board = jnp.broadcast_to(z2_linear(geo, p["2_grid/geo_in_half"], use_bf16=bf), (B, 144, cg))

    w0_l, w0_r = _make_z2_splat(ent_xy0, ent_valid & ent_ok0)
    w20_l, w20_r = _make_z2_splat(ent_xy20, ent_valid & ent_ok20)
    aux_v = jnp.concatenate([dec_valid[:, 9:23], rec_valid], axis=1) & aux_ok
    w_aux_l, w_aux_r = _make_z2_splat(aux_xy, aux_v)
    w_ap_l, w_ap_r = w_aux_l[:, :, :6], w_aux_r[:, :, :6]
    w_dc_l, w_dc_r = w_aux_l[:, :, :14], w_aux_r[:, :, :14]
    w_rec_l, w_rec_r = w_aux_l[:, :, 14:], w_aux_r[:, :, 14:]

    s_ap = linear(rms(z_dec[:, 9:15]), p["2_grid/aux_dec_send"], use_bf16=bf)
    s_rec = linear(rms(x_rec), p["2_grid/aux_rec_send"], use_bf16=bf)
    board = board + 0.5 * jnp.concatenate([
        bmm(w_ap_l, s_ap, use_bf16=bf) + bmm(w_rec_l, s_rec, use_bf16=bf),
        bmm(w_ap_r, s_ap, use_bf16=bf) + bmm(w_rec_r, s_rec, use_bf16=bf),
    ], axis=-1)

    pair_bias = pair12(ent_xy0, ent_valid & ent_ok0, ent_xy20, ent_valid & ent_ok20, ent_edge)
    pb_all = linear(pair_bias, p["1_entity/pair_w"], use_bf16=bf).reshape(B, cfg.n_ent, cfg.n_ent, cfg.ent_layers, cfg.ent_heads)
    pb_all = pb_all.transpose(3, 0, 4, 1, 2)

    ex_layers = (0, 2) if cfg.ent_layers == 3 else (1, 3)
    ex_idx = 0
    lb_ratios = []
    for i in range(cfg.ent_layers):
        k = f"1_entity/{i}"
        q, kk, vv = jnp.split(entity_linear(rms(x_ent, p[k + "/n1"]), p[k + "/qkv"]), 3, axis=-1)
        x_ent = x_ent + 0.5 * entity_linear(mha(q, kk, vv, ent_valid, cfg.ent_heads, pb_all[i], use_bf16=bf), p[k + "/o"])
        g1, u1 = jnp.split(entity_linear(rms(x_ent, p[k + "/n2"]), p[k + "/gate_up"]), 2, axis=-1)
        x_ent = x_ent + 0.5 * entity_linear(nn.silu(g1) * u1, p[k + "/down"])
        x_ent = jnp.where(ent_valid[..., None], x_ent, 0.0)

        if i in ex_layers:
            ex = ex_idx
            ex_idx += 1
            er = rms(x_ent)
            s0 = linear(er, p[f"2_grid/ex{ex}_send"], use_bf16=bf)
            s20 = linear(er, p[f"2_grid/ex{ex}_send20"], use_bf16=bf)
            add_l = bmm(w0_l, s0, use_bf16=bf) + bmm(w20_l, s20, use_bf16=bf)
            add_r = bmm(w0_r, s0, use_bf16=bf) + bmm(w20_r, s20, use_bf16=bf)
            board = board + 0.5 * jnp.concatenate([add_l, add_r], axis=-1)

            b_hw = board.reshape(B, 16, 9, cg)
            for bi in range(cfg.grid_blocks_per_ex):
                bk = f"2_grid/ex{ex}_b{bi}"
                dil = 1 if ex == 0 else 2
                h_n = z2_rms(b_hw, p[bk + "/n1_half"])
                w_c = z2_weight_conv3x3(p[bk + "/conv_half"])
                b_hw = b_hw + 0.5 * nn.silu(conv2d(h_n, w_c, dilation=dil, use_bf16=bf))
                h2 = z2_rms(b_hw, p[bk + "/n2_half"])
                gg = z2_linear(h2, p[bk + "/gate_half"], use_bf16=bf)
                uu = z2_linear(h2, p[bk + "/up_half"], use_bf16=bf)
                b_hw = b_hw + 0.5 * z2_linear(nn.silu(gg) * uu, p[bk + "/down_half"], use_bf16=bf)

            b_hw_in = b_hw
            b_hw = _z2_lane_broadcast_fast(b_hw, p, ex, bf)
            if spatial_probe:
                lb_ratios.append(jnp.std(b_hw - b_hw_in) / jnp.maximum(jnp.std(b_hw_in), 1.e-6))
            board = b_hw.reshape(B, 144, cg)

            br = z2_rms(board, p["2_grid/final_n_half"])
            g_l, g_r = br[..., :ch], br[..., ch:]
            read = bmm(w0_l.swapaxes(1, 2), g_l, use_bf16=bf) + bmm(w0_r.swapaxes(1, 2), g_r, use_bf16=bf)
            x_ent = x_ent + 0.5 * linear(read, p[f"2_grid/ex{ex}_get"], use_bf16=bf)
            x_ent = jnp.where(ent_valid[..., None], x_ent, 0.0)

    x_ent = rms(x_ent, p["1_entity/final_n"])
    board_n = z2_rms(board, p["2_grid/final_n_half"])

    bg_l, bg_r = board_n[..., :ch], board_n[..., ch:]
    read_dc = bmm(w_dc_l.swapaxes(1, 2), bg_l, use_bf16=bf) + bmm(w_dc_r.swapaxes(1, 2), bg_r, use_bf16=bf)
    read_rec = bmm(w_rec_l.swapaxes(1, 2), bg_l, use_bf16=bf) + bmm(w_rec_r.swapaxes(1, 2), bg_r, use_bf16=bf)
    z_dec = z_dec.at[:, 9:23, :].add(0.5 * linear(read_dc, p["2_grid/aux_dec_get"], use_bf16=bf))
    z_dec = jnp.where(dec_valid[..., None], z_dec, 0.0)
    x_rec = x_rec + 0.5 * linear(read_rec, p["2_grid/aux_rec_get"], use_bf16=bf)
    x_rec = jnp.where(rec_valid[..., None], x_rec, 0.0)

    b_43 = board_n.reshape(B, 4, 4, 3, 3, 2, ch).mean(axis=(2, 4))
    c_sym = jnp.concatenate([0.5 * (b_43[..., 0, :] + b_43[..., 1, :]), jnp.abs(b_43[..., 0, :] - b_43[..., 1, :])], axis=-1)
    x_coarse = linear(c_sym.reshape(B, 12, cg), p["2_grid/coarse_proj"], use_bf16=bf)

    mem = jnp.concatenate([x_ent, x_coarse, x_rec], axis=1)
    mem_valid = jnp.concatenate([ent_valid, jnp.ones((B, 12), bool), rec_valid], axis=1)
    mk, mv = jnp.split(linear(mem, p["3_plan/mem_kv"], use_bf16=bf), 2, axis=-1)

    for i in range(cfg.plan_layers):
        k = f"3_plan/{i}"
        sq, sk, sv = jnp.split(linear(rms(z_dec, p[k + "/n1"]), p[k + "/sqkv"], use_bf16=bf), 3, axis=-1)
        z_dec = z_dec + 0.5 * linear(mha(sq, sk, sv, dec_valid, cfg.plan_heads, use_bf16=bf), p[k + "/so"], use_bf16=bf)
        cq = linear(rms(z_dec, p[k + "/n2"]), p[k + "/cq"], use_bf16=bf)
        z_dec = z_dec + 0.5 * linear(mha(cq, mk, mv, mem_valid, cfg.plan_heads, use_bf16=bf), p[k + "/co"], use_bf16=bf)
        g1, u1 = jnp.split(linear(rms(z_dec, p[k + "/n3"]), p[k + "/gate_up"], use_bf16=bf), 2, axis=-1)
        z_dec = z_dec + 0.5 * linear(nn.silu(g1) * u1, p[k + "/down"], use_bf16=bf)
        z_dec = jnp.where(dec_valid[..., None], z_dec, 0.0)
    z_dec = rms(z_dec, p["3_plan/final_n"])

    # Tile head (Z2-equivariant sub-pixel + split-family EffectOracle)
    ct = cfg.c_tile
    fine = z2_linear(board_n, p["2_grid/up_half"], use_bf16=bf)
    fine = fine.reshape(B, 16, 9, 2, 2, ct).transpose(0, 1, 4, 2, 3, 5).reshape(B, 32, 18, ct)
    if cfg.use_fine_sym_dw:
        fine = fine + 0.5 * nn.silu(conv2d(fine, sym_weight_dw3x3(p["4_heads/fine_sym_dw"]), use_bf16=bf))

    fine = rms(fine)
    fine_even = even_pool_2d(fine)
    fine_4 = jnp.where(hand_even[:, :, None, None, None], fine_even[:, None], fine[:, None])

    sp_f = hand_is_spell[:, :, None, None].astype(F32)
    cf_gated = jnp.concatenate([cf * (1.0 - sp_f), cf * sp_f], axis=-1)
    cf_proj = linear(cf_gated, p["4_heads/cf_proj"].reshape(2 * cfg.c_cf, ct), use_bf16=bf).reshape(B, 4, 32, 18, ct)

    a_f, b_f, q_tile = jnp.split(linear(z_dec[:, 1:5], p["4_heads/tile_film"], use_bf16=bf), 3, axis=-1)
    a_f = 0.5 * smooth_tanh(a_f)
    u = nn.silu(fine_4 * (1.0 + a_f[:, :, None, None, :]) + b_f[:, :, None, None, :] + cf_proj).reshape(B, 4, 576, ct)
    u_n = rms(u)
    q_raw = linear(q_tile, p["4_heads/tile_local"].T, use_bf16=bf)
    q_n = q_raw * lax.rsqrt(jnp.mean(q_raw * q_raw, axis=-1, keepdims=True) + 1.0)

    home_odd = jnp.concatenate([p["4_heads/home_half"], p["4_heads/home_half"][:, ::-1]], axis=1)
    home_even = even_pool_2d(home_odd[None, ..., None])[0, ..., 0]
    home = jnp.where(hand_even[:, :, None], home_even.reshape(1, 1, 576), home_odd.reshape(1, 1, 576))
    phys_bias = linear(cf_gated, p["4_heads/alpha_phys"].reshape(2 * cfg.c_cf, 1), use_bf16=bf)[..., 0]

    dot_term = bmm(u_n, q_n[..., None], use_bf16=bf)[..., 0] * (ct ** -0.5)
    tile_raw = dot_term + home + phys_bias
    if tile_shift_test is not None:
        tile_raw = tile_raw + tile_shift_test
    tile_logits, zloss_tile = centered_soft_cap(tile_raw, mask, cfg.cap_tile, zloss_quad=False, zloss_thresh=6.5)
    if spatial_probe:
        return dict(board=board_n, b43=b_43, lb_ratios=jnp.stack(lb_ratios),
                    fine=fine, dot=dot_term, raw=tile_raw,
                    logits=tile_logits, mask=mask, phys=phys_bias)

    # Unified 7-way action head: [WAIT, card0..3, abil0..1]
    avail = jnp.concatenate([mask.any(axis=-1), legal_opt[:, 4:6]], axis=-1)
    p_tile = lax.stop_gradient(nn.softmax(tile_logits, axis=-1) * mask.astype(F32))
    u_exp = bmm(p_tile[:, :, None, :], jnp.tanh(u_n), use_bf16=bf)[:, :, 0, :]
    cf_exp = bmm(p_tile[:, :, None, :], cf, use_bf16=bf)[:, :, 0, :]
    cf_max = jnp.max(jnp.where(mask[..., None], cf, -1e4), axis=2)
    cf_max = jnp.where(avail[:, :4, None], cf_max, 0.0)
    cf_stats = jnp.concatenate([cf_exp, cf_max], axis=-1)
    sp_3 = hand_is_spell[:, :, None].astype(F32)
    cf_stats_gated = jnp.concatenate([cf_stats * (1.0 - sp_3), cf_stats * sp_3], axis=-1)

    tval = _tile_value_summary(tile_raw, tile_logits, mask)
    tval_gated = jnp.concatenate([tval * (1.0 - sp_3), tval * sp_3], axis=-1)

    c_cards = (
        z_dec[:, 1:5]
        + linear(u_exp, p["4_heads/opt_u_proj"], use_bf16=bf)
        + linear(cf_stats_gated, p["4_heads/opt_cf_proj"].reshape(4 * cfg.c_cf, cfg.d_plan), use_bf16=bf)
        + linear(tval_gated, p["4_heads/opt_tval_proj"].reshape(2 * N_TVAL, cfg.d_plan), use_bf16=bf)
    )
    c_all = jnp.concatenate([c_cards, z_dec[:, 9:11]], axis=1)

    can_act = avail.any(axis=-1)
    c_mean = jnp.sum(jnp.where(avail[..., None], c_all, 0.0), axis=1) / jnp.maximum(avail.sum(axis=1, keepdims=True).astype(F32), 1.0)
    c_max = jnp.where(can_act[..., None], jnp.max(jnp.where(avail[..., None], c_all, -1e4), axis=1), 0.0)
    econ = _economy_features(dec_tok, dec_valid, avail)
    wait_in = jnp.concatenate([z_dec[:, 0], c_mean, c_max], axis=-1)
    wait_h = nn.silu(linear(wait_in, p["4_heads/wait_w1"], use_bf16=bf) + linear(econ, p["4_heads/econ_proj"], use_bf16=bf))
    wait_tok = rms(z_dec[:, 0] + 0.5 * linear(wait_h, p["4_heads/wait_w2"], use_bf16=bf))

    tok7 = jnp.concatenate([wait_tok[:, None, :], c_all], axis=1)
    mask7 = jnp.concatenate([jnp.ones((B, 1), dtype=bool), avail], axis=1)
    mean7 = jnp.sum(jnp.where(mask7[..., None], tok7, 0.0), axis=1, keepdims=True) / mask7.sum(axis=1, keepdims=True)[..., None].astype(F32)
    h7 = rms(tok7 + nn.silu(linear(jnp.concatenate([tok7, tok7 - mean7], axis=-1), p["4_heads/act_compare"], use_bf16=bf)))
    act_raw = linear(h7, p["4_heads/act_out"], use_bf16=bf)[..., 0]
    act_raw = act_raw.at[:, 0].add(p["4_heads/wait_bias"][0].astype(F32))
    act_logits, zloss_act = centered_soft_cap(act_raw, mask7, cfg.cap_act, zloss_quad=False, zloss_thresh=6.0)

    logits = (act_logits, tile_logits)
    if not training:
        return logits, None
    h = 0.5 * (board_n[..., :ch] + board_n[..., ch:])
    aux_spatial = linear(h, p["2_grid/aux_spatial_half"].reshape(ch, 8), use_bf16=bf)
    aux_val = linear(z_dec[:, 0], p["4_heads/aux_val"], use_bf16=bf)
    aux_bel = linear(z_dec[:, 0], p["4_heads/aux_belief"], use_bf16=bf)
    return logits, (aux_val, aux_bel, aux_spatial, (zloss_act, zloss_tile))
