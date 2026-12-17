"""Schema 4.2 wire decoders. Actor and Critic do not share packed gathers."""
from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from .config import SCHEMA_MAJOR, SCHEMA_MINOR, STRIDE_U32

VALID = 1 << 16
EMPTY = 0xFFFFFFFF
EVEN_OK = (np.arange(576) % 18 != 0) & (np.arange(576) >= 18)
CRIT_IDX = np.array([*range(15), 23, *range(40, 104)], dtype=np.int32)


def check_tokens(u: np.ndarray, *, private: bool) -> None:
    """Host boundary. Check the entire vocabulary before indexing a static table."""
    if u.dtype != np.uint32 or u.shape[-1] != STRIDE_U32:
        raise ValueError("Expected packed uint32[... ,3712]")
    n = 104 if private else 88
    h = u[..., :n]
    ids, valid = h & 65535, (h & VALID) != 0
    idx = np.arange(n)
    card_slot = (((idx >= 1) & (idx <= 22)) | ((idx >= 24) & (idx <= 39))
                 | ((idx >= 88) & (idx <= 99)))
    defined = ((card_slot & (ids >= 1) & (ids <= 224)) |
               ((idx >= 40) & (idx <= 87) & (ids >= 257) & (ids <= 1703)) |
               ((idx == 0) & (ids == 1792)) |
               ((idx == 23) & (ids == 1793)) |
               ((idx == 100) & (ids == 1794)))
    if np.any(np.where(valid, ~defined, h != 0)):
        raise ValueError("Unknown vocabulary id or nonzero padding")
    dyn = u[..., 384:384 + 32 * n]
    if np.any(((dyn & 0x7F80) == 0x7F80) | ((dyn & 0x7F800000) == 0x7F800000)):
        raise ValueError("Nonfinite dynamic feature")
    if np.any((h[..., 40:88] >> 24) > 48):
        raise ValueError("Invalid target reference")


def _packed(u, *, private):
    if isinstance(u, np.ndarray):
        check_tokens(u, private=private)
    if u.dtype != jnp.uint32 or u.shape[-1] != STRIDE_U32:
        raise ValueError("Expected packed uint32[... ,3712]")
    return jnp.asarray(u)


def _bits(w, start, n):
    shift = jnp.arange(start, start + n, dtype=jnp.uint32)
    return ((w[..., None] >> shift) & 1) != 0


def _hand_bits(u):
    return ((u[..., 1:5] & VALID) != 0) & _bits(u[..., 176], 0, 4)


def legal_masks(u):
    """Action masks including the even-footprint origin and boundary exclusion."""
    u = jnp.asarray(u)
    act = _bits(u[..., 176], 0, 6)
    even = _bits(u[..., 176], 8, 4)
    tile = _bits(u[..., 104:176], 0, 32).reshape(*u.shape[:-1], 4, 576)
    tile &= _hand_bits(u)[..., None] & (~even[..., None] | jnp.asarray(EVEN_OK))
    return jnp.concatenate([tile.any(axis=-1), act[..., 4:]], axis=-1), tile


def unpack_h2_card_onchip(u: jax.Array, compact_cards: jax.Array) -> jax.Array:
    """One chip, [2E,3712] and [cap,576,4] → [2E,4,576,4].

    Counts and compact stride are checked by the producer before DMA. No
    popcount or rank clipping is needed, even at maximum occupancy.
    """
    if (u.ndim != 2 or u.shape[-1] != STRIDE_U32 or u.dtype != jnp.uint32
            or compact_cards.shape[1:] != (576, 4) or compact_cards.dtype != jnp.uint32
            or not 0 < compact_cards.shape[0] <= 4 * len(u)):
        raise ValueError("Invalid H2-Card wire dimensions")
    u = jnp.asarray(u)
    has_tiles = u[:, 104:176].reshape(-1, 4, 18).any(axis=-1)
    eligible = (_hand_bits(u) & has_tiles).ravel()
    ranks = jnp.cumsum(eligible.astype(jnp.int32)) - 1
    safe = jnp.where(eligible, ranks, compact_cards.shape[0])
    padded = jnp.concatenate((compact_cards, jnp.zeros((1, 576, 4), jnp.uint32)))
    return padded[safe].reshape(len(u), 4, 576, 4)


def upxy_centered(w, valid):
    """Preserve exact X reflection and separate (0,0) from a missing point."""
    sx = (w & 65535).astype(jnp.int32)
    sy = (w >> 16).astype(jnp.int32)
    ok = valid & (w != jnp.uint32(EMPTY)) & (sx <= 18000) & (sy <= 32000)
    xy = jnp.stack((sx - 9000, sy), axis=-1).astype(jnp.float32) * jnp.float32(.001)
    return jnp.where(ok[..., None], xy, -99.), ok


def _tokens(headers, fields, static_tab, *, private):
    if static_tab.shape != (2048, 64):
        raise ValueError("Expected STATIC_TAB[2048,64]")
    ids = (headers & 65535).astype(jnp.int32)
    valid = (headers & VALID) != 0
    if private:
        # Remove the auxiliary label even before bitcasting the private fields.
        fields = fields.at[:, 100 * 32 + 15].set(fields[:, 100 * 32 + 15] & jnp.uint32(0xffff0000))
    dyn = lax.bitcast_convert_type(fields, jnp.bfloat16).reshape(*ids.shape, 64)
    t = jnp.arange(ids.shape[1])
    hand = (1 <= t) & (t <= 4)
    if private:
        hand |= (88 <= t) & (t <= 91)
    # Only hand tokens have an hf16. Queue, cycle and pending keep base row 124.
    static_idx = jnp.where(hand & (ids == 124), 229 + (dyn[..., 16] > 0).astype(jnp.int32), ids)
    table = jnp.clip(jnp.asarray(static_tab, jnp.float32), -4.0, 4.0).astype(jnp.bfloat16)
    stat = table.at[static_idx].get(mode="fill")
    return jnp.concatenate([dyn, stat], axis=-1), ids, valid


def _entities(u, tok, valid):
    ok = valid[:, 40:88]
    xy, m = upxy_centered(u[:, 192:240], ok)
    xy20, m20 = upxy_centered(u[:, 240:288], ok & (tok[:, 40:88, 41] != 0))
    edge = (u[:, 40:88] >> 24).astype(jnp.int32) - 1
    return xy, m, xy20, m20, edge


def decode_actor_public(u, oracle_u32, static_tab):
    """Slice public headers and dynamics *before* conversion or lookup."""
    u = _packed(u, private=False)
    if oracle_u32.ndim == 2 and oracle_u32.shape == (len(u), 9216):
        oracle_u32 = oracle_u32.reshape(len(u), 4, 576, 4)
    if u.ndim != 2 or oracle_u32.shape != (len(u), 4, 576, 4) or oracle_u32.dtype != jnp.uint32:
        raise ValueError("Expected one [4,576,4] uint32 oracle per public seat")
    tok, ids, valid = _tokens(u[:, :88], u[:, 384:3200], static_tab, private=False)
    aux_valid = jnp.concatenate([valid[:, 9:23], valid[:, 24:40]], axis=1)
    aux_xy, aux_ok = upxy_centered(u[:, 336:366], aux_valid)
    opt, tile = legal_masks(u)
    return (
        tok[:, 40:88], ids[:, 40:88], valid[:, 40:88], *_entities(u, tok, valid),
        tok[:, :24], ids[:, :24], valid[:, :24],
        tok[:, 24:40], ids[:, 24:40], valid[:, 24:40],
        aux_xy, aux_ok, jnp.asarray(oracle_u32), tile, opt,
        _bits(u[:, 176], 8, 4), _bits(u[:, 176], 12, 4),
    )


def decode_critic_pair(u, z_eff_ab, b_t_ab, draw_rate, static_tab):
    """Decode logical pairs [B,2,3712] or a per-chip role-major [2B,3712]."""
    u = _packed(u, private=True)
    if u.ndim == 3 and u.shape[1] == 2:
        u = u.swapaxes(0, 1).reshape(-1, STRIDE_U32)
    if u.ndim != 2 or len(u) % 2:
        raise ValueError("Expected logical pairs of two seats")
    n = len(u)
    tok, ids, valid = _tokens(u[:, :104], u[:, 384:], static_tab, private=True)
    xy_e, ok_e, xy_g, ok_g, edge_e = _entities(u, tok, valid)
    xy_a, ok_a = upxy_centered(u[:, 336:342], valid[:, 9:15])
    xy_p, ok_p = upxy_centered(u[:, 368:372], valid[:, 96:100])
    xy = jnp.full((n, 80, 2), -99., jnp.float32)
    ok = jnp.zeros((n, 80), bool)
    xy = xy.at[:, 9:15].set(xy_a).at[:, 16:64].set(xy_e).at[:, 72:76].set(xy_p)
    ok = ok.at[:, 9:15].set(ok_a).at[:, 16:64].set(ok_e).at[:, 72:76].set(ok_p)
    xy20, ok20 = xy.at[:, 16:64].set(xy_g), ok.at[:, 16:64].set(ok_g)
    edge = jnp.full((n, 80), -1, jnp.int32)
    edge = edge.at[:, 16:64].set(jnp.where(edge_e >= 0, 16 + edge_e, -1))

    def paired(x):
        return x.reshape(2, n // 2, *x.shape[1:]).swapaxes(0, 1)

    features = (tok[:, CRIT_IDX], ids[:, CRIT_IDX], valid[:, CRIT_IDX], xy, ok, xy20, ok20, edge)
    priors = (z_eff_ab, b_t_ab, draw_rate)
    return (*map(paired, features), *(jnp.broadcast_to(jnp.asarray(x, jnp.float32), (n // 2,))
                                    for x in priors))
