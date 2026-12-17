"""First-principles Single Joint PPO + Convex Forward-KL Mana Prior + PPG + Critic loss."""
from __future__ import annotations

import math

import jax
from jax import lax, nn
import jax.numpy as jnp

from .contracts import legal_masks

# (k3_joint, k3_act, k3_tile)
KL_LIMITS = (0.025, 0.025, 0.090)
# (ppg_kl_act, ppg_kl_tile)
PPG_KL_LIMITS = (0.020, 0.050)
F = jnp.float32
STOP = lax.stop_gradient


def _gather(x, index):
    return jnp.take_along_axis(x, index[..., None], axis=-1)[..., 0]


def _hand(x, slot):
    """slot in 0..6 -> hand index clip(slot-1, 0, 3)."""
    idx = jnp.clip(slot - 1, 0, 3)[..., None, None]
    return jnp.take_along_axis(x, idx, axis=-2)[..., 0, :]


def act_mask7(opt_legal):
    return jnp.concatenate((jnp.ones(opt_legal.shape[:-1] + (1,), dtype=bool), opt_legal), axis=-1)


def _logp(x, legal):
    dummy = (~legal.any(-1, keepdims=True)) & (jnp.arange(x.shape[-1]) == 0)
    return nn.log_softmax(jnp.where(legal, x.astype(F), jnp.where(dummy, 0., -1.e9)), -1)


def logps(logits, opt_legal, tile_legal):
    return _logp(logits[0], act_mask7(opt_legal)), _logp(logits[1], tile_legal)


def selected(lp, actions):
    """Log-probabilities for sampled (slot in 0..6, tile in 0..575)."""
    slot = actions[..., 0].astype(jnp.int32)
    tile = actions[..., 1].astype(jnp.int32)
    card = (slot >= 1) & (slot <= 4)
    return jnp.stack((
        _gather(lp[0], slot),
        jnp.where(card, _gather(_hand(lp[1], slot), tile), 0.),
    ), axis=-1)


def hl_targets(y):
    c = -.5 * ((-1.5 + .06 * jnp.arange(51, dtype=F) - y[..., None]) / .045) ** 2
    return STOP(nn.softmax(c, -1))


def _ce(z, y):
    return -(nn.log_softmax(z.astype(F), -1) * STOP(y)).sum(-1)


def _ce_idx(z, target, mask):
    index = jnp.where(mask, target, 0).astype(jnp.int32)
    return -_gather(nn.log_softmax(z.astype(F), -1), index)


def bce_pos(z, y, weight):
    y = STOP(y.astype(F))
    return weight * y * nn.softplus(-z.astype(F)) + (1. - y) * nn.softplus(z.astype(F))


def _safe_mean(values, mask, count):
    return jnp.where(mask, values, 0.).sum(dtype=F) / jnp.maximum(STOP(count), 1.)


def _mana_play_target(packed, opt_legal):
    """R3-aligned monotone 4Hz play probability target p(mana)."""
    m = packed[..., 186].astype(F) * jnp.float32(1.e-4)
    p = jnp.where(
        m <= 5.0, 0.025,
        jnp.where(
            m <= 7.0, 0.025 + 0.0075 * (m - 5.0),
            jnp.where(
                m <= 9.0, 0.04 + 0.02 * (m - 7.0),
                jnp.where(
                    m <= 9.65, 0.08 + (0.17 / 0.65) * (m - 9.0),
                    0.25 + (0.40 / 0.35) * jnp.clip(m - 9.65, 0.0, 0.35),
                ),
            ),
        ),
    )
    return m, jnp.where(opt_legal.any(-1), p, 0.0)


def mana_prior_7way(packed, opt_legal):
    """Smooth monotone 4Hz reference prior q(a | mana) over [WAIT, c0..3, a0..1].

    Forward KL CE(q, pi) - H(q) is strictly convex with bounded gradient
    (pi - q) in [-1, 1], simultaneously preventing 0% paralysis, 97% spam,
    and spell/card extinction with a single clean term.
    """
    _, p = _mana_play_target(packed, opt_legal)
    n_leg = jnp.maximum(opt_legal.sum(-1, keepdims=True).astype(F), 1.0)
    q_wait = (1.0 - p)[..., None]
    q_opt = jnp.where(opt_legal, p[..., None] / n_leg, 0.0)
    q = jnp.concatenate((q_wait, q_opt), axis=-1)
    q_ent = -jnp.where(q > 0.0, q * jnp.log(jnp.maximum(q, 1.e-8)), 0.0).sum(-1)
    return STOP(q), STOP(q_ent)


def full_mana_leak_kl(lp_act, packed, opt_legal):
    """One-sided Wait-vs-Play forward KL at m >= 9.5 (zero uniform distortion on card choice).

    Active only when m >= 9.5 AND P(play) < p(m); C1-smooth (value and gradient both
    vanish continuously at P(play) == p(m)) with bounded gradient.
    """
    m, p = _mana_play_target(packed, opt_legal)
    lp_wait = lp_act[..., 0]
    lp_play = nn.logsumexp(jnp.where(opt_legal, lp_act[..., 1:], -1.e9), axis=-1)
    p_play = jnp.exp(lp_play)
    p_c = STOP(jnp.clip(p, 1.e-6, 1.0 - 1.e-6))
    h_bin = STOP(-(p_c * jnp.log(p_c) + (1.0 - p_c) * jnp.log(1.0 - p_c)))
    kl_bin = jnp.maximum(-((1.0 - p_c) * lp_wait + p_c * lp_play) - h_bin, 0.0)
    active = STOP(opt_legal.any(-1) & (m >= 9.5) & (p_play < p_c))
    return jnp.where(active, kl_bin, 0.0)


# Counts layout:
# 0: free, 1: card, 2: valid, 3: legal_cards_multi_tile, 4: legal_cards_any,
# 5: chosen_multi_tile, 6: play_multi_opt
# PPG adds 7: wdl, 8: delta, 9: spatial
FREE, CARD, VALID_C, LEGAL_MULTI_TILE, LEGAL_CARDS, CHOSEN_MULTI_TILE, PLAY_MULTI_OPT = range(7)
WDL, DELTA, SPATIAL = range(7, 10)


def _masks(batch, opt, tile):
    a = batch["actions"]
    valid = batch["valid"].astype(bool)
    free = valid & opt.any(-1)
    slot = a[..., 0].astype(jnp.int32)
    play = free & (slot > 0)
    card = play & (slot <= 4)
    tile_m = _hand(tile, slot)
    return valid, free, play, card, tile_m


def ppo_counts(batch):
    opt, tile = legal_masks(batch["packed"])
    valid, free, play, card, tile_m = _masks(batch, opt, tile)
    rows = (
        free,
        card,
        valid,
        free[..., None] & (tile.sum(-1) >= 2),
        free[..., None] & tile.any(-1),
        card & (tile_m.sum(-1) >= 2),
        play & (opt.sum(-1) >= 2),
    )
    return STOP(jnp.stack([m.sum(dtype=F) for m in rows]))


def actor_counts(batch):
    valid = batch["valid"].astype(bool)
    labels = (
        valid & batch["wdl_valid"].astype(bool),
        valid & batch["delta_valid"].astype(bool),
        valid[..., None] & batch["spatial_valid"].astype(bool),
    )
    return jnp.concatenate((ppo_counts(batch), STOP(jnp.stack([m.sum(dtype=F) for m in labels]))))


def critic_masks(batch):
    valid = batch["valid"].astype(bool)
    return valid, valid & batch["short_valid"].astype(bool), valid & batch["wdl_valid"].astype(bool)


def critic_counts(batch):
    lm, sm, wm = critic_masks(batch)
    replay = batch["is_replay"].astype(bool)
    rows = (lm, sm, wm, lm & ~replay, lm & replay, wm & ~replay, wm & replay)
    return STOP(jnp.stack([m.sum(dtype=F) for m in rows]))


def ev_sums(logits, targets, mask):
    centers = -1.5 + .06 * jnp.arange(51, dtype=F)
    pred = (nn.softmax(STOP(logits).astype(F), -1) * centers).sum(-1)
    y = jnp.where(mask, targets, 0.)
    error = jnp.where(mask, pred - y, 0.)
    return STOP(jnp.stack((mask.sum(dtype=F), y.sum(), jnp.square(y).sum(),
                           error.sum(), jnp.square(error).sum())))


def _head_entropies(lp, opt, tile):
    """Normalized entropies: (h_gate_equiv, h_opt_cond, h_tile_4) for clear telemetry."""
    m7 = act_mask7(opt)
    # 1. Binary WAIT vs PLAY entropy
    lp_wait = lp[0][..., 0]
    p_wait = jnp.clip(jnp.exp(lp_wait), 1.e-7, 1. - 1.e-7)
    p_play = 1. - p_wait
    h_gate = -(p_wait * jnp.log(p_wait) + p_play * jnp.log(p_play)) / math.log(2.0)
    # 2. Conditional non-WAIT option entropy
    lp_opt_cond = _logp(lp[0][..., 1:], opt)
    u_o = jnp.where(opt, lp_opt_cond, 0.)
    h_opt = -(jnp.exp(u_o) * u_o).sum(-1) / jnp.log(jnp.maximum(opt.sum(-1), 2).astype(F))
    # 3. Per-card tile entropy
    u_t = jnp.where(tile, lp[1], 0.)
    h_tile = -(jnp.exp(u_t) * u_t).sum(-1) / jnp.log(jnp.maximum(tile.sum(-1), 2).astype(F))
    return h_gate, h_opt, h_tile, m7


def _sample_summary(lp, opt, tile, batch):
    valid, free, play, card, tile_m = _masks(batch, opt, tile)
    cur = selected(lp, batch["actions"])
    old = STOP(batch["old_logp"])
    d_act = jnp.where(free, cur[..., 0] - old[..., 0], 0.)
    d_tile = jnp.where(card, cur[..., 1] - old[..., 1], 0.)
    d_joint = d_act + d_tile
    k3_j = jnp.expm1(d_joint) - d_joint
    k3_a = jnp.expm1(d_act) - d_act
    k3_t = jnp.expm1(d_tile) - d_tile
    h_g, h_o, h_t, m7 = _head_entropies(lp, opt, tile)
    return valid, free, play, card, tile_m, d_joint, (k3_j, k3_a, k3_t), (h_g, h_o, h_t), m7


def actor_stats(lp, batch, counts):
    opt, tile = legal_masks(batch["packed"])
    _, free, play, card, _, _, (k3_j, k3_a, k3_t), (h_g, h_o, h_t), _ = _sample_summary(lp, opt, tile, batch)
    ks = jnp.stack((
        _safe_mean(k3_j, free, counts[FREE]),
        _safe_mean(k3_a, free, counts[FREE]),
        _safe_mean(k3_t, card, counts[CARD]),
    ))
    hs = jnp.stack((
        _safe_mean(h_g, free, counts[FREE]),
        _safe_mean(h_o, play & (opt.sum(-1) >= 2), counts[PLAY_MULTI_OPT]),
        _safe_mean(h_t, free[..., None] & (tile.sum(-1) >= 2), counts[LEGAL_MULTI_TILE]),
    ))
    return ks, hs


def _tile_chain_weights(logp_act, opt_legal, tile_legal):
    """Exact Chain-Rule weights pi(card_c | s) for tile entropy & z-loss."""
    return STOP(jnp.where(opt_legal[..., :4] & tile_legal.any(-1), jnp.exp(logp_act[..., 1:5]), 0.0))


def ppo_loss(logits, aux, batch, counts, beta_prior, beta_tile):
    """Single Joint PPO + Forward-KL Mana Prior + Chain-Rule Conditional Tile Entropy."""
    opt, tile = legal_masks(batch["packed"])
    lp = logps(logits, opt, tile)
    valid, free, play, card, tile_m, d_joint, (k3_j, k3_a, k3_t), (h_g, h_o, h_t), m7 = _sample_summary(
        lp, opt, tile, batch)
    adv = STOP(jnp.where(free, batch["adv"], 0.))

    # 1. Exact single-denominator joint PPO
    ratio = jnp.exp(jnp.clip(d_joint, -15., 15.))
    pg_elem = -jnp.minimum(ratio * adv, jnp.clip(ratio, .8, 1.2) * adv)
    pg_loss = _safe_mean(pg_elem, free, counts[FREE])

    ks = jnp.stack((
        _safe_mean(k3_j, free, counts[FREE]),
        _safe_mean(k3_a, free, counts[FREE]),
        _safe_mean(k3_t, card, counts[CARD]),
    ))
    hs = jnp.stack((
        _safe_mean(h_g, free, counts[FREE]),
        _safe_mean(h_o, play & (opt.sum(-1) >= 2), counts[PLAY_MULTI_OPT]),
        _safe_mean(h_t, free[..., None] & (tile.sum(-1) >= 2), counts[LEGAL_MULTI_TILE]),
    ))
    chosen_ht = _gather(h_t, jnp.clip(batch["actions"][..., 0].astype(jnp.int32) - 1, 0, 3))
    h_chosen = _safe_mean(chosen_ht, card & (tile_m.sum(-1) >= 2), counts[CHOSEN_MULTI_TILE])

    # 2. Convex forward-KL to mana prior + one-sided high-mana Wait-vs-Play anti-leak KL
    q, q_ent = mana_prior_7way(batch["packed"], opt)
    ce_prior = -(q * jnp.where(m7, lp[0], 0.)).sum(-1)
    kl_prior = _safe_mean(jnp.maximum(ce_prior - q_ent, 0.), free, counts[FREE])
    kl_leak = _safe_mean(full_mana_leak_kl(lp[0], batch["packed"], opt), free, counts[FREE])

    # 3. Chain-Rule scaled tile entropy and z_loss (consistent with 1/counts[FREE] joint PPO)
    w_tile = _tile_chain_weights(lp[0], opt, tile)
    tile_ent_chain = _safe_mean((w_tile * jnp.where(tile.sum(-1) >= 2, h_t, 0.0)).sum(-1), free, counts[FREE])
    z_act, z_tile = aux[3]
    z = _safe_mean(z_act, free, counts[FREE]) + _safe_mean((w_tile * z_tile).sum(-1), free, counts[FREE])
    v = aux[0][..., :51]
    val_loss = _safe_mean(_ce(v, hl_targets(jnp.where(valid, batch["g"], 0.))), valid, counts[VALID_C])

    loss = (
        pg_loss + STOP(beta_prior) * kl_prior + 0.06 * kl_leak
        - STOP(beta_tile) * tile_ent_chain + 1.e-3 * z + 0.08 * val_loss
    )
    terms = jnp.stack((pg_loss, kl_prior, hs[2], val_loss, z))
    return loss, dict(
        k3=ks, h_frac=hs, terms=terms, h_tile_chosen=h_chosen,
        actor_val_sums=ev_sums(v, batch["g"], valid),
    )


def _exact_kl(a, b):
    delta = b - STOP(a)
    return (jnp.exp(STOP(a)) * (jnp.expm1(delta) - delta)).sum(-1)


def ppg_kl_sums(anchor, lp, opt, tile, valid):
    free = valid & opt.any(-1)
    cards = free[..., None] & tile.any(-1)
    s_act = jnp.where(free, _exact_kl(anchor[0], lp[0]), 0.).sum(dtype=F)
    s_tile = jnp.where(cards, _exact_kl(anchor[1], lp[1]), 0.).sum(dtype=F)
    return jnp.stack((s_act, s_tile)), jnp.stack((free.sum(dtype=F), cards.sum(dtype=F)))


def ppg_loss(logits, aux, batch, counts, anchor):
    opt, tile = legal_masks(batch["packed"])
    valid, free, _, _, _ = _masks(batch, opt, tile)
    lp = logps(logits, opt, tile)
    sums, _ = ppg_kl_sums(anchor, lp, opt, tile, valid)
    kl_act = sums[0] / jnp.maximum(STOP(counts[FREE]), 1.)
    kl_tile = sums[1] / jnp.maximum(STOP(counts[LEGAL_CARDS]), 1.)
    kd = kl_act + 0.5 * kl_tile

    value, belief, spatial, (z_act, z_tile) = aux
    long = _safe_mean(_ce(value[..., :51], hl_targets(jnp.where(valid, batch["g"], 0.))), valid, counts[VALID_C])
    known = valid & batch["wdl_valid"].astype(bool)
    wdl = _safe_mean(_ce_idx(value[..., 51:54], batch["wdl"], known), known, counts[WDL])
    h_target = jnp.where(valid[..., None], batch["opp_hand"], 0.)
    hand = _safe_mean(bce_pos(belief[..., :256], h_target, 16.).mean(-1), valid, counts[VALID_C])
    elx = _safe_mean(_ce_idx(belief[..., 256:272], batch["opp_elx"], valid), valid, counts[VALID_C])
    dm = valid & batch["delta_valid"].astype(bool)
    delta = _safe_mean(_ce_idx(belief[..., 272:288], batch["delta_hp"], dm), dm, counts[DELTA])
    sm = valid[..., None] & batch["spatial_valid"].astype(bool)
    shape = spatial.shape[:-1] + (2, 4)
    truth = jnp.where(sm[..., None, :, None], batch["spatial"].reshape(shape), 0.)
    cells = bce_pos(spatial.reshape(shape), truth, 12.).mean(axis=(-3, -1))
    sp = _safe_mean(cells, sm, counts[SPATIAL])
    w_tile = _tile_chain_weights(anchor[0], opt, tile)
    z = _safe_mean(z_act, free, counts[FREE]) + _safe_mean((w_tile * z_tile).sum(-1), free, counts[FREE])

    loss = kd + 1.0 * long + 0.25 * wdl + 0.08 * hand + 0.04 * elx + 0.04 * delta + 0.20 * sp + 1.e-3 * z
    terms = jnp.stack((kd, long, wdl, hand, elx, delta, sp, z))
    return loss, dict(terms=terms)


def critic_loss(predictions, batch, counts):
    long, short, wdl = predictions[:3]
    lm, sm, wm = critic_masks(batch)
    cl = _ce(long, hl_targets(jnp.where(lm, batch["y"], 0.)))
    cw = _ce_idx(wdl, batch["wdl"], wm)
    vl = _safe_mean(cl, lm, counts[0])
    vs = _safe_mean(_ce(short, hl_targets(jnp.where(sm, batch["gs"], 0.))), sm, counts[1])
    vw = _safe_mean(cw, wm, counts[2])
    rep = batch["is_replay"].astype(bool)
    return vl + 0.4 * vs + 0.3 * vw, dict(
        long=vl, short=vs, wdl=vw, replay=(lm & rep).sum(dtype=F),
        online_long=_safe_mean(cl, lm & ~rep, counts[3]), replay_long=_safe_mean(cl, lm & rep, counts[4]),
        online_wdl=_safe_mean(cw, wm & ~rep, counts[5]), replay_wdl=_safe_mean(cw, wm & rep, counts[6]),
        online_ev_sums=ev_sums(long, batch["y"], lm & ~rep),
    )


def training_schedule(update: int, frames: int, total_frames: int) -> dict:
    if total_frames < 1 or frames < 0 or update < 0:
        raise ValueError("invalid schedule position")
    warm = min((update + 1) / 150.0, 1.0)
    frac = min(frames / total_frames, 1.0)
    # Cosine decay of LR after 20% of total frames: 1.5e-4 -> 1.5e-5
    if frac <= 0.20:
        base_lr = 1.5e-4
    else:
        p = (frac - 0.20) / 0.80
        base_lr = 1.5e-5 + 0.5 * (1.5e-4 - 1.5e-5) * (1.0 + math.cos(math.pi * p))
    # Prior KL: 0.04 (0..60M) -> log-linear 0.004 (250M) -> 0.0005 (1.5B) -> 0.0 (3.0B)
    if frames <= 60_000_000:
        beta_prior = 0.04
    elif frames <= 250_000_000:
        t = (frames - 60_000_000) / 190_000_000
        beta_prior = 0.04 * (0.1 ** t)
    elif frames <= 1_500_000_000:
        t = (frames - 250_000_000) / 1_250_000_000
        beta_prior = 0.004 * (0.125 ** t)
    elif frames <= 3_000_000_000:
        t = (frames - 1_500_000_000) / 1_500_000_000
        beta_prior = 0.0005 * (1.0 - t)
    else:
        beta_prior = 0.0
    # Tile entropy: 0.008 (0..100M) -> log-linear 0.002 (600M) -> 0.0005 (2.5B)
    if frames <= 100_000_000:
        beta_tile = 0.008
    elif frames <= 600_000_000:
        t = (frames - 100_000_000) / 500_000_000
        beta_tile = 0.008 * (0.25 ** t)
    elif frames <= 2_500_000_000:
        t = (frames - 600_000_000) / 1_900_000_000
        beta_tile = 0.002 * (0.25 ** t)
    else:
        beta_tile = 0.0005
    stage = 1 if frames < 800_000_000 else (2 if frac < 0.85 else 3)
    return dict(
        stage=stage, update=int(update), frames=int(frames), total_frames=int(total_frames),
        lr=float(base_lr * warm), beta_prior=float(beta_prior), beta_tile=float(beta_tile),
        ppg_every=16 if stage == 3 else 8,
    )
