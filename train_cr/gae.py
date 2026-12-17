"""Pure zero-sum GAE (lambda=0.99, zero PBRS), light 5% TerminalReplay and PPG aux targets."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DECISION_TICKS, STRIDE_U32
from .collect_rng import _derive, _unit

GAMMA = 0.9998
SHORT_GAMMA = 0.985
LAMBDA_POLICY = 0.99
LAMBDA_VALUE = 0.99


def decode_values(long, short, b, s):
    import jax
    import jax.numpy as jnp

    centers = jnp.arange(-25, 26, dtype=jnp.float32) * 0.06

    def mean(x):
        return (jax.nn.softmax(x.astype(jnp.float32), axis=-1) * centers).sum(-1)

    return jax.lax.stop_gradient((jnp.clip(b + s * mean(long), -1.0, 1.0), mean(short)))


def short_reward(prev_hp, curr_hp, prev_crowns, curr_crowns, wasted, sign):
    hp = np.asarray(curr_hp, np.float64) - np.asarray(prev_hp, np.float64)
    crowns = np.asarray(curr_crowns, np.float64) - np.asarray(prev_crowns, np.float64)
    wasted = np.asarray(wasted, np.float64)
    delta = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
    return sign * (0.65 * np.clip(delta / 1500.0, -1.0, 1.0)
                   + 0.25 * (crowns[..., 0] - crowns[..., 1])
                   + 0.008 * (wasted[..., 1] - wasted[..., 0]))


def gae(reward, value, tail_value, done, valid, *, gamma, lam):
    """Interleaved two-bank GAE for arrays [chips, time, envs] and [chips, 2, envs]."""
    value = np.asarray(value, np.float64)
    reward = np.asarray(reward, np.float64)
    tail_value = np.asarray(tail_value, np.float64)
    done, valid = np.asarray(done, bool), np.asarray(valid, bool)
    c, t, e = value.shape
    if not t or t % 2 or tail_value.shape != (c, 2, e):
        raise ValueError("each bank requires its own tail and equal time axis")
    if not all(np.isfinite(x).all() for x in (reward[valid], value, tail_value)):
        raise FloatingPointError("nonfinite reward or frozen value")
    next_v = np.concatenate((value[:, 2:], tail_value), axis=1)
    delta = np.where(valid, reward + gamma * np.where(done, 0.0, next_v) - value, 0.0)
    link = valid & ~done
    advantage = delta.copy()
    for i in range(t - 3, -1, -1):
        advantage[:, i] += (gamma * lam) * link[:, i] * advantage[:, i + 2]
    return advantage


@dataclass(frozen=True)
class Returns:
    valid: np.ndarray
    winner: np.ndarray
    adv: np.ndarray
    g: np.ndarray
    gs: np.ndarray


def compute_returns(rollout) -> Returns:
    """100% pure zero-sum terminal +-1 returns (no tower-HP PBRS bias)."""
    r = rollout
    p = np.asarray(r["first_side"], np.int32)
    sign = 1 - 2 * p
    done = np.asarray(r["done"], bool)
    fault = np.asarray(r["fault"]) != 0
    accepted = np.asarray(r["accepted"], bool)
    valid = ~fault & accepted.all(-1)
    outcome = np.asarray(r["winner"], np.int32)
    if not np.isin(outcome[valid & done], [-1, 0, 1]).all():
        raise ValueError("invalid terminal winner")
    winner = np.where(done & valid, outcome * sign, 0)
    for key, offset in (("episode_id", 0), ("decision_index", 1), ("first_side", 0)):
        x = np.asarray(r[key], np.int64)
        if np.any((x[:, :-2] + offset != x[:, 2:]) & valid[:, :-2] & ~done[:, :-2]):
            raise ValueError(f"nonterminal transition discontinuity in {key}")
    rs = short_reward(r["prev_hp"], r["curr_hp"], r["prev_crowns"],
                      r["curr_crowns"], r["wasted"], sign)
    v, vs = np.asarray(r["v"], np.float64), np.asarray(r["vs"], np.float64)
    adv = gae(winner, v, r["tail_v"], done, valid, gamma=GAMMA, lam=LAMBDA_POLICY)
    av = gae(winner, v, r["tail_v"], done, valid, gamma=GAMMA, lam=LAMBDA_VALUE)
    avs = gae(rs, vs, r["tail_vs"], done, valid, gamma=SHORT_GAMMA, lam=LAMBDA_VALUE)
    g = np.where(valid, np.clip(v + av, -1.0, 1.0), 0.0)
    gs = np.where(valid, np.clip(vs + avs, -1.5, 1.5), 0.0)
    return Returns(valid, winner, adv, g, gs)


def _learners(array, signed=False):
    second = array[:, :, :array.shape[2] // 2]
    return np.concatenate((array, -second if signed else second), axis=2)


def _feature(packed, start, end, column):
    off = 384 + column // 2
    w = packed[..., off + 32 * start:off + 32 * end:32]
    bits = w & np.uint32(0xffff0000) if column & 1 else w << np.uint32(16)
    return bits.view(np.float32)


def belief_labels(packed, valid):
    enabled = ((packed[..., 100] >> 16) & 1).astype(bool)
    if np.any(valid & ~enabled):
        raise ValueError("private supervision is absent from a training seat")
    elx = np.where(valid, _feature(packed, 100, 101, 30)[..., 0], 0)
    hand_ok = valid[..., None] & (((packed[..., 88:92] >> 16) & 1) != 0)
    base = np.where(hand_ok, _feature(packed, 88, 92, 22) * 256, 0)
    hand = np.zeros((*valid.shape, 256), np.uint8)
    np.put_along_axis(hand, base.astype(np.int32), 1, axis=-1)
    hand[..., 0] = 0
    return hand, elx.astype(np.int32)


def _occupied_cells(packed):
    heads = packed[..., 46:88]
    dynamic = packed[..., 384 + 46 * 32:384 + 88 * 32].reshape(*heads.shape, 32)
    hits = np.nonzero(heads & 65536)
    coord = packed[..., 198:240][hits]
    x, y = (coord & 65535).astype(np.int32), (coord >> 16).astype(np.int32)
    attrs = dynamic[(*hits, slice(0, 8))]
    hp = (attrs[:, 2] & np.uint32(0xffff0000)).view(np.float32)
    ok = ((x <= 18000) & (y <= 32000) & (hp > 0) & ((attrs[:, 6] & 0x7fff) == 0)
          & ((attrs[:, 4] >> 16) == 0x3f80))
    own = (attrs[:, 0] & 0xffff) == 0x3f80
    air = (attrs[:, 7] & 0xffff) == 0x3f80
    hits = hits[:-1]
    if not ok.all():
        hits = tuple(a[ok] for a in hits)
        x, y, own, air = x[ok], y[ok], own[ok], air[ok]
    col = (x - (x > 9000)) // 2000
    cell = 9 * np.minimum(y // 2000, 15) + col
    channel = 2 * (~own).astype(np.int32) + air
    return hits, cell, channel


def _future_valid(r, valid, steps):
    t = valid.shape[1]
    gap = steps * 2
    mask = np.zeros_like(valid)
    if t <= gap:
        return mask
    ok = valid[:, gap:].copy()
    done = np.asarray(r["done"], bool)
    for k in range(0, gap, 2):
        sl = slice(k, k + t - gap)
        ok &= valid[:, sl] & ~done[:, sl]
    eid, idx = np.asarray(r["episode_id"]), np.asarray(r["decision_index"], np.int64)
    tick = np.asarray(r["packed"][:, :, :valid.shape[2], 177], np.int64)
    ok &= (eid[:, gap:] == eid[:, :-gap]) & (idx[:, gap:] - idx[:, :-gap] == steps)
    ok &= tick[:, gap:] - tick[:, :-gap] == DECISION_TICKS * steps
    mask[:, :-gap] = ok
    return mask


def auxiliary_labels(rollout, valid):
    c, t, e = valid.shape
    rows = e + e // 2
    u = rollout["packed"][:, :, :rows]
    hand, elx = belief_labels(u, _learners(valid))
    delta_valid = _learners(_future_valid(rollout, valid, 20))
    delta = np.zeros_like(delta_valid, dtype=np.int32)
    if t > 40:
        hp = u[..., 179:185].astype(np.int32)
        net = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
        gain = np.clip(net[:, 40:] - net[:, :-40], -1500, 1500)
        bucket = np.minimum(15, (8 * (gain + 1500)) // 1500)
        delta[:, :-40] = np.where(delta_valid[:, :-40], bucket, 0)
    spatial = np.zeros((c, t, rows, 144, 8), np.uint8)
    spatial_valid = np.zeros((c, t, rows, 2), bool)
    for h, steps in enumerate((4, 8)):
        spatial_valid[..., h] = _learners(_future_valid(rollout, valid, steps))
    for chip in np.flatnonzero(spatial_valid.any(axis=(1, 2, 3))):
        for start in range(8, t, 16):
            (time_i, row), cell, channel = _occupied_cells(u[chip, start:start + 16])
            for h, gap in enumerate((8, 16)):
                pos = time_i + start - gap
                ok = (pos >= 0) & spatial_valid[chip, pos, row, h]
                if ok.all():
                    spatial[chip, pos, row, cell, 4 * h + channel] = 1
                else:
                    spatial[chip, pos[ok], row[ok], cell[ok], 4 * h + channel[ok]] = 1
    return dict(opp_hand=hand, opp_elx=elx, delta_hp=delta, delta_valid=delta_valid,
                spatial=spatial, spatial_valid=spatial_valid)


@dataclass
class _Episode:
    episode_id: int
    next_decision: int
    seen: int = 0
    blocked: bool = False
    saved: list = field(default_factory=list)


_REP_FIELDS = dict(
    u=np.uint32, decision_index=np.uint32, winner=np.int8, steps_to_terminal=np.int16,
)


class TerminalReplay:
    """Bounded FIFO ring of finished mid-game states (2 samples/game, 5% Critic mix)."""

    def __init__(self, capacity=32768, per_episode=2, seed=0):
        self.capacity = int(capacity)
        self.per_episode = int(min(per_episode, capacity))
        self._seed = int(seed)
        self._pending: dict[tuple[int, int, int], _Episode] = {}
        self._count = self._head = 0
        self._data: dict[str, np.ndarray] = {}

    def __len__(self):
        return self._count

    def _allocate(self):
        if not self._data:
            for k, dt in _REP_FIELDS.items():
                tail = (2, STRIDE_U32) if k == "u" else ()
                self._data[k] = np.empty((self.capacity, *tail), dt)

    def observe(self, r, returns: Returns, paired):
        valid = returns.valid
        c, t, e = valid.shape
        span = t // 2
        pos = np.arange(c * t * e).reshape(c, span, 2, e).transpose(0, 2, 3, 1).ravel()

        def ordered(x):
            return np.asarray(x).ravel()[pos]

        episode = ordered(r["episode_id"])
        decision = ordered(r["decision_index"]).astype(np.int64, copy=False)
        done = ordered(r["done"]).astype(bool, copy=False)
        ok_step = ordered(valid)
        boundary = np.ones(pos.size, bool)
        boundary[1:] = (episode[1:] != episode[:-1]) | done[:-1]
        boundary[::span] = True
        start = np.flatnonzero(boundary)
        stop = np.r_[start[1:], pos.size]
        lengths = stop - start
        slots = list(zip(*np.unravel_index(start // span, (c, 2, e))))
        broken = ~ok_step
        broken[1:] |= (decision[1:] != decision[:-1] + 1) & ~boundary[1:]
        blocked = np.logical_or.reduceat(broken, start)
        games, seen = [], np.empty(start.size, np.int64)
        for i, (s, slot) in enumerate(zip(start, slots)):
            game = self._pending.get(slot) if s % span == 0 else None
            if game is None or game.episode_id != episode[s]:
                game = _Episode(int(episode[s]), int(decision[s]))
            if blocked[i] or game.next_decision != decision[s]:
                game.blocked = True
                game.saved.clear()
            blocked[i] = game.blocked
            games.append(game)
            seen[i] = game.seen
        draws = _unit(_derive(self._seed, 0x525356, np.arange(t)[None, :, None] % 2,
                              np.arange(c)[:, None, None], np.arange(e)[None, None, :],
                              r["first_side"], r["episode_id"], r["decision_index"]))
        ix = np.arange(pos.size)
        seg = np.repeat(np.arange(len(start)), lengths)
        age = ix + (seen - start)[seg]
        k = self.per_episode
        take = np.where(age < k, age, (ordered(draws) * (age + 1)).astype(np.int64))
        rep = take < k
        last = np.full((len(start), min(k, int(age.max()) + 1)), -1, np.int64)
        np.maximum.at(last, (seg[rep], take[rep]), ix[rep])
        ends = stop - 1
        chip, time_i, row = np.unravel_index(pos[ends], valid.shape)
        order = np.lexsort((row, chip, time_i))
        finished = order[done[ends[order]]]
        closed = finished[~blocked[finished]]
        committed = 0
        if len(closed):
            lens = age[ends[closed]] + 1
            grp, cols = np.nonzero(np.arange(last.shape[1]) < lens[:, None])
            n = len(grp)
            self._allocate()
            grp, cols = closed[grp[-self.capacity:]], cols[-self.capacity:]
            dest = (self._head + np.arange(n - len(grp), n)) % self.capacity
            chosen = last[grp, cols]
            fresh = chosen >= 0
            q = chosen[fresh]
            rows = dest[fresh]
            src = np.unravel_index(pos[q], returns.winner.shape)
            self._data["decision_index"][rows] = r["decision_index"][src]
            packets = self._data["u"]
            for dst, idx in zip(rows, zip(*src)):
                packets[dst] = paired[idx]
            for i in np.flatnonzero(~fresh):
                sample = games[grp[i]].saved[cols[i]]
                self._data["decision_index"][dest[i]] = sample["decision_index"]
                packets[dest[i]] = sample["u"]
            term = pos[ends[grp]]
            dt = r["decision_index"].ravel()[term].astype(np.int64) - self._data["decision_index"][dest]
            self._data["winner"][dest] = returns.winner.ravel()[term]
            self._data["steps_to_terminal"][dest] = np.clip(dt, 0, 32767)
            self._head = (self._head + n) % self.capacity
            self._count = min(self.capacity, self._count + n)
            committed = n
        for i in finished:
            self._pending.pop(slots[i], None)
        for i in np.flatnonzero(~done[ends] & (stop % span == 0)):
            end, game = ends[i], games[i]
            game.next_decision = int(decision[end]) + 1
            game.seen += int(lengths[i])
            if not game.blocked:
                for j, q in enumerate(last[i]):
                    if q < 0:
                        continue
                    idx = np.unravel_index(pos[q], valid.shape)
                    di = r["decision_index"][idx]
                    if j == len(game.saved):
                        game.saved.append(dict(decision_index=di, u=paired[idx].copy()))
                    else:
                        game.saved[j]["decision_index"] = di
                        game.saved[j]["u"][:] = paired[idx]
            self._pending[slots[i]] = game
        return committed

    def _draw(self, count, rng):
        return (self._head - self._count + rng.integers(self._count, size=count)) % self.capacity

    def state_dict(self):
        order = (np.arange(self._count) + self._head - self._count) % max(self.capacity, 1)
        return dict(capacity=self.capacity, per_episode=self.per_episode, seed=self._seed,
                    data={k: a[order] for k, a in self._data.items()})

    def load_state_dict(self, state):
        if (state["capacity"], state["per_episode"]) != (self.capacity, self.per_episode):
            raise ValueError("terminal replay geometry mismatch")
        data = state["data"]
        n = len(data["u"]) if data else 0
        if data:
            self._allocate()
            for k, rows in data.items():
                self._data[k][:n] = rows
        self._pending.clear()
        self._count, self._head, self._seed = n, n % self.capacity, int(state["seed"])


def _mix_replay(online, replay: TerminalReplay, seed, critic_k, *, write_u=True, max_frac=0.05):
    """Mix up to 5% terminal replay into Critic batches (ramped over first 4096 samples)."""
    c, t, e = online["valid"].shape
    if not len(replay) or max_frac <= 0:
        return None
    rng = np.random.default_rng(seed)
    chosen = []
    scale = int(round(1.0 / max_frac))
    numerator, denominator = min(len(replay), 4096), scale * 4096
    carry = denominator // 2
    for i in range(t):
        ix = np.flatnonzero(online["valid"][:, i])
        n, carry = divmod(carry + len(ix) * numerator, denominator)
        if n:
            flat = rng.choice(ix, n, replace=False)
            chosen.append((flat // e, np.full(n, i, np.int32), flat % e))
    if not chosen:
        return None
    idx = tuple(np.concatenate(parts) for parts in zip(*chosen))
    src = replay._draw(len(idx[0]), rng)
    rec = replay._data
    dest, packets = online["u"], rec["u"]
    if write_u:
        for slot, draw in zip(zip(*idx), src):
            dest[slot] = packets[draw]
    winner = rec["winner"][src]
    g = winner * (GAMMA ** rec["steps_to_terminal"][src].astype(np.float64))
    online["y"][idx] = np.clip(g, -1.5, 1.5).astype(np.float32)
    online["gs"][idx] = 0.0
    online["short_valid"][idx] = False
    online["wdl"][idx] = 1 + winner.astype(np.int32)
    online["wdl_valid"][idx] = True
    online["is_replay"][idx] = True
    return idx, src, packets


def prepare_targets(rollout, replay: TerminalReplay, *, seed, critic_k, need_aux=True):
    r = rollout
    u = r["packed"]
    c, t, e = r["done"].shape
    rows = e + e // 2
    returns = compute_returns(r)
    valid = returns.valid
    wdl_valid = valid & np.asarray(r["done"], bool)
    actor_u = r.get("actor_packed", u[:, :, :rows])
    actor = dict(
        packed=actor_u, oracle=r["oracle"], actions=r["actions"], old_logp=r["old_logp"],
        valid=_learners(valid), adv=_learners(returns.adv, True).astype(np.float32),
        g=_learners(returns.g, True).astype(np.float32),
    )
    if need_aux:
        actor.update(wdl=1 + _learners(returns.winner, True), wdl_valid=_learners(wdl_valid),
                     **auxiliary_labels(r, valid))
    pair = u.reshape(c, t, 2, e, STRIDE_U32).swapaxes(2, 3)
    zeros = np.zeros((c, t, e), np.float32)
    critic = dict(
        u=pair, z=zeros, b=zeros, d=np.full((c, t, e), 0.015, np.float32),
        y=np.where(valid, np.clip(returns.g, -1.5, 1.5), 0.0).astype(np.float32),
        gs=returns.gs.astype(np.float32), wdl=1 + returns.winner, valid=valid,
        short_valid=valid.copy(), wdl_valid=wdl_valid.copy(), is_replay=np.zeros_like(valid),
    )
    inserted = replay.observe(r, returns, pair)
    if len(replay) and isinstance(actor_u, np.ndarray) and np.shares_memory(actor_u, pair):
        actor["packed"] = actor_u.copy()
    patch = _mix_replay(critic, replay, seed, critic_k, write_u=("critic_packets" not in r))
    if "critic_packets" in r:
        critic["packets"] = r["critic_packets"]
        if patch is not None:
            (ci, ti, ei), src, rec_u = patch
            counts = [int(np.count_nonzero(ci == ch)) for ch in range(c)]
            m = max(counts)
            if m > 0:
                if t * e >= 256:
                    m = min(t * e, ((m + 255) // 256) * 256)
                pt = np.full((c, m), t, np.int32)
                pe = np.zeros((c, m), np.int32)
                pu = np.zeros((c, m, 2, STRIDE_U32), np.uint32)
                for ch in range(c):
                    sel = np.flatnonzero(ci == ch)
                    n = len(sel)
                    if n:
                        pt[ch, :n] = ti[sel]
                        pe[ch, :n] = ei[sel]
                        for k_i, s_i in enumerate(src[sel]):
                            pu[ch, k_i] = rec_u[s_i]
                critic["replay_patch"] = (pt, pe, pu)
            else:
                critic["replay_patch"] = None
        else:
            critic["replay_patch"] = None
    candidates = int(actor["valid"].sum())
    metrics = dict(
        valid_seats=candidates, valid_transitions=int(valid.sum()),
        terminal_transitions=int(wdl_valid.sum()), engine_steps=int(valid.size),
        engine_faults=int(np.count_nonzero(~valid)), need_aux=bool(need_aux),
        faults=int(np.count_nonzero(r["fault"])),
        rejected_seats=int(np.count_nonzero(~r["accepted"].astype(bool))),
        replay_inserted=inserted, replay_size=len(replay),
        replay_samples=int(critic["is_replay"].sum()),
    )
    return actor, critic, metrics
