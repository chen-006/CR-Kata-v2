"""Interleaved two-bank TPU rollout collector for CR-Clean (7-way + conditional tile)."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import threading
from time import perf_counter

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from sim.crsim_vecenv_v2 import CrSimV2TablesHandle, CrSimVecEnvV2
from . import contracts, ppo
from .collect_rng import RNG_VERSION, action_keys, card_caps, drop_bits, first_sides
from .config import NUM_CHIPS as C, STRIDE_U32
from .critic import critic_forward
from .gae import decode_values
from .model import actor_forward, apply_eval_temp_jax


def act_to_physical(actions, p):
    """[logical role*E+j, 2=(slot,tile)] -> [physical side, j, 2], on each chip."""
    a = actions.reshape(2, p.shape[0], 2)
    s = p.astype(bool)[:, None]
    physical = jnp.stack((jnp.where(s, a[1], a[0]), jnp.where(s, a[0], a[1])))
    slot = physical[..., 0]
    tile = jnp.where((slot >= 1) & (slot <= 4), physical[..., 1], 0)
    return jnp.stack((slot, tile), -1).astype(jnp.int32)


def _sample(logits, packed, keys):
    lp = ppo.logps(logits, *contracts.legal_masks(packed))
    draw = jax.vmap(jax.random.categorical)
    slot = draw(keys[:, 0], lp[0]).astype(jnp.int32)
    hand_i = jnp.clip(slot - 1, 0, 3)
    tile = draw(keys[:, 1], lp[1][jnp.arange(slot.size), hand_i]).astype(jnp.int32)
    card = (slot >= 1) & (slot <= 4)
    actions = jnp.stack((slot, jnp.where(card, tile, 0)), -1).astype(jnp.int32)
    return actions, ppo.selected(lp, actions)


def _draining_logits(logits, frozen, which, first):
    n = which.shape[0]
    width = max(1, n // 4)
    blocks = (n + 2 * width - 2) // width
    one = jnp.cumsum(which)
    split = ((n - one[-1] + width - 1) // width) * width
    positions = jnp.where(which == 0, jnp.arange(n) - one, split + one - 1)
    order = jnp.zeros((blocks * width,), jnp.int32).at[positions].set(
        jnp.arange(n, dtype=jnp.int32) + first)

    def infer(args):
        second, rows = args
        weights = jax.tree_util.tree_map(lambda a, b: jnp.where(second, b, a), *frozen)
        return logits(weights, rows)

    out = lax.map(infer, (jnp.arange(blocks) * width >= split, order.reshape(blocks, width)))
    return tuple(x.reshape((-1, *x.shape[2:]))[positions] for x in out)


def check_h2(batch, e, *, padding=False):
    u = batch.packed.reshape(C, 2 * e, STRIDE_U32)
    legal = (u[..., 176, None] >> np.arange(4, dtype=np.uint32)) & 1
    has_tile = u[..., 104:176].reshape(C, 2 * e, 4, 18).any(-1)
    valid = (u[..., 1:5] & 65536) != 0
    if not np.array_equal(legal, has_tile) or np.any(has_tile & ~valid):
        raise ValueError("inconsistent hand and tile mask")
    counts = has_tile.sum(axis=(1, 2))
    cap = next(x for x in card_caps(e) if x >= counts.max())
    if not np.array_equal(counts, batch.counts) or cap != batch.cap:
        raise ValueError("H2-Card eligibility/count/cap mismatch")
    h = batch.oracle
    if (u.dtype != np.uint32 or not u.flags.c_contiguous or h.dtype != np.uint32
            or h.shape != (C, cap, 576, 4) or not h.flags.c_contiguous):
        raise ValueError("invalid compact pitch")
    if padding:
        for chip, count in enumerate(counts):
            if np.any(h[chip, count:]):
                raise ValueError("nonzero H2-Card padding")
    return has_tile


def _columns(specs):
    def field(name, dtype):
        return np.fromiter((getattr(x, name) for x in specs), dtype=dtype, count=len(specs))
    return dict(
        first_side=field("p", np.uint8),
        episode_id=field("episode_id", np.int64),
        decision_index=field("decision_index", np.uint32),
        pair_id=field("pair_id", np.int64),
        oid=field("oid", np.int64),
        opp_temp=np.fromiter((0.5 if x.sharp else 1.0 for x in specs), dtype=np.float32, count=len(specs)),
    )


class _SpecColumns:
    def __init__(self, specs, e):
        self.specs = specs
        self.fields = {k: v.reshape(C, e) for k, v in _columns(specs).items()}

    def advance(self, specs, done):
        self.specs = specs
        f = self.fields
        f["decision_index"] = f["decision_index"] + np.uint32(1)
        rows = np.flatnonzero(done)
        if rows.size:
            starts = _columns([specs[i] for i in rows])
            for name, values in starts.items():
                if name != "decision_index":
                    f[name] = f[name].copy()
                f[name].reshape(len(specs))[rows] = values


def _transition(new, current_fault, p):
    m = new.meta
    acc = new.accepted.reshape(C, -1, 2)
    fault = np.bitwise_or(new.fault, current_fault & 6)
    out = dict(
        accepted=np.where(p[..., None], acc[..., ::-1], acc).astype(bool),
        fault=fault,
        wasted=np.stack((m["blue_wasted_elixir"], m["red_wasted_elixir"]), -1),
    )
    for name in ("done", "winner", "tick", "next_tick", "prev_crowns", "curr_crowns",
                 "prev_towers_hp", "curr_towers_hp"):
        out[name.replace("towers_", "")] = m[name]
    return {name: a.reshape(C, -1, *a.shape[1:]).copy() if name != "accepted" else a
            for name, a in out.items()}


def _root_fault(batch, e):
    fault = batch.fault
    if not fault.any():
        return fault
    missing = (batch.packed.reshape(C, 2, e, -1)[..., 0] == 0).any(1).ravel()
    return fault | (missing.astype(np.uint8) << 2)


def _check_clock(batch, next_tick):
    tick = batch.packed.reshape(C, 2, next_tick.shape[-1], -1)[..., 177]
    if np.any((tick != next_tick[:, None]) & (batch.fault.reshape(C, 1, -1) == 0)):
        raise RuntimeError("transition clock and successor packet differ")


@dataclass
class _Bank:
    env: CrSimVecEnvV2
    current: object
    spare: object = None
    pending: int | None = None
    cols: _SpecColumns | None = None


class Collector:
    """Two interleaved simulators with on-chip 3D oracle ring and zero-copy H2-Card."""

    def __init__(self, cfg, league, *, tables=None, seed=0, workers=2,
                 ghost_ticks=60, k=16, use_bf16=None, clocks=(0, 0),
                 drop_rate=0.05, sequential=False):
        self.cfg, self.league = cfg, league
        self.e = e = int(league.envs_per_chip)
        if e <= 0 or e % 4 or k <= 0 or len(clocks) != 2 or min(clocks) < 0:
            raise ValueError("paired play requires E%4=0, two clocks, positive K")
        self.l = e + e // 2
        self.n = C * e
        self.k, self.seed, self.clocks = int(k), int(seed), list(map(int, clocks))
        self.ghost_ticks, self.drop_rate = int(ghost_ticks), float(drop_rate)
        self.p = first_sides(e)
        self.sequential = bool(sequential)
        self.bf16 = cfg.bf16_act if use_bf16 is None else bool(use_bf16)
        self.metrics: dict = {}
        self._hits = Counter({cap: 0 for cap in card_caps(e)})
        self._execs = {}
        self._verified = set()
        self._frozen = {}
        self._bank_keys = [(), ()]
        self._op_lock = threading.Lock()
        self._last_which = [None, None]
        self._dev_which = [None, None]
        self._last_temp = [None, None]
        self._dev_temp = [None, None]
        self._packed_pool = [None, None]
        self._packed_slot = 0
        self._started = False
        self._poisoned = False
        self._stack = ExitStack()
        self._banks: list[_Bank] = []
        self.devices = jax.local_devices()[:C]
        if not self.sequential and len(self.devices) != C:
            raise RuntimeError("four local chips required")
        self._p_dev = None if self.sequential else self._shard(self.p.reshape(C, self.e))
        self._bg = None if self.sequential else self._stack.enter_context(
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="rollout-bg"))
        try:
            self.tables = tables or self._stack.enter_context(CrSimV2TablesHandle())
            self.static = self.tables.static_tables_v4()[0]
            for bank in range(2):
                env = self._stack.enter_context(CrSimVecEnvV2(
                    self.n, tables_handle=self.tables, num_threads=workers,
                    seed=(self.seed + bank), decision_ticks=5, auto_reset=False,
                    ghost_horizon=ghost_ticks, ghost_idle_mode=1, enable_god_ghost=False,
                    include_privileged=True))
                league.start(bank, env)
                self._banks.append(_Bank(env, env.pack_v4(**self._opts(bank))))
            self._init_kernels()
        except BaseException:
            self.close()
            raise

    def _init_kernels(self):
        wrap = jax.jit if self.sequential else jax.pmap
        self._value = wrap(self._critic_chunk)
        self._unpack = wrap(contracts.unpack_h2_card_onchip)
        if self.sequential:
            self._act = jax.jit(self._actor)
        else:
            self._empty = jax.pmap(self._empty_chip, static_broadcasted_argnums=(1,))
            self._record = jax.pmap(self._act_and_record, donate_argnums=(0,),
                                    in_axes=(0, None, 0, 0, 0, 0, 0, 0, 0, 0))
            self._value_ring = jax.pmap(self._critic_from_ring, in_axes=(0, 0, None, 0, 0, 0))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for slot in self._banks:
            if slot.pending is not None:
                slot.env.wait_step_v4()
                slot.pending = None
        self._stack.close()
        self._frozen.clear()
        self._execs.clear()
        self._packed_pool = [None, None]

    def state_dict(self):
        if self._poisoned or any(slot.pending is not None for slot in self._banks):
            raise RuntimeError("checkpoint needs a committed, drained rollout")
        return dict(clocks=list(self.clocks), seed=self.seed, rng_version=RNG_VERSION)

    def _opts(self, bank, *, offset=0, mode=3):
        return dict(layout=2, n_chip=C, oracle_mode=mode, first_side=self.p,
                    drop=drop_bits(self.seed, bank, self.e, self.clocks[bank] + offset,
                                   self.drop_rate), include_privileged=True)

    def _shard(self, x):
        if hasattr(jax, "device_put_sharded"):
            return jax.device_put_sharded(list(x), self.devices)
        sharding = jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.asarray(self.devices), ("chip",)),
            jax.sharding.PartitionSpec("chip"))
        return jax.device_put(x, sharding)

    def _expand(self, u, h):
        ex = self._execs[h.shape[1]]
        if self.sequential:
            return tuple(ex(u[i], h[i]) for i in range(C))
        return ex(u, h)

    def verify_wire(self, bank):
        slot = self._banks[bank]
        h2 = slot.current
        check_h2(h2, self.e, padding=True)
        dense = slot.env.pack_v4(**self._opts(bank, mode=1))
        if not np.array_equal(h2.packed, dense.packed) or np.any(dense.fault):
            raise AssertionError("H1 and H2 root mismatch")
        u = h2.packed.reshape(C, 2 * self.e, -1)
        actual = np.asarray(self._expand(u, h2.oracle)).reshape(dense.oracle.shape)
        if not np.array_equal(actual, dense.oracle):
            raise AssertionError("H2-Card unpack differs from H1")
        count = int(h2.counts.sum())
        if count:
            self._verified.add(h2.cap)
        return count

    def precompile(self):
        if self._started:
            return
        e = self.e
        prefix = () if self.sequential else (C,)
        u = np.zeros((*prefix, 2 * e, STRIDE_U32), np.uint32)
        for cap in card_caps(e):
            h = np.zeros((*prefix, cap, 576, 4), np.uint32)
            self._execs[cap] = self._unpack.lower(u, h).compile()
        self.metrics["wire_cards"] = [self.verify_wire(bank) for bank in range(2)]
        self.metrics["wire_live_cards"] = max(self.metrics["wire_cards"])
        self.metrics["bucket_compiles"] = len(self._execs)
        self.metrics["wire_diff"] = 0
        self._started = True

    def warmup_wait(self, steps: int = 24):
        """Test-only helper: advance both banks with WAIT past the opening banner."""
        zeros = np.zeros(self.n, np.int32)
        for bank, slot in enumerate(self._banks):
            for _ in range(steps):
                slot.env.step_async_v4(zeros, zeros, zeros, zeros,
                                       **self._opts(bank, offset=1), out=slot.spare)
                new = slot.env.wait_step_v4()
                self.league.advance(bank, slot.env, new.meta["done"], new.meta["winner"],
                                    new.fault, new.accepted)
                self.clocks[bank] += 1
                slot.spare, slot.current = slot.current, new
            slot.cols = None

    def _actor(self, pa, frozen, u, dense, p, keys, which, opp_temp):
        def logits(params, rows):
            obs = contracts.decode_actor_public(u[rows], dense[rows], self.static)
            return actor_forward(params, obs, self.cfg, training=False, use_bf16=self.bf16)[0]

        live = logits(pa, slice(self.l))
        opp = (logits(frozen[0], slice(self.l, None)) if len(frozen) == 1
               else _draining_logits(logits, frozen, which, self.l))
        opt_opp, tile_opp = contracts.legal_masks(u[self.l:])
        opp = (
            apply_eval_temp_jax(opp[0], opt_opp, opp_temp),
            jnp.where(tile_opp, opp[1] / opp_temp[:, None, None], -1.e9),
        )
        z = tuple(jnp.concatenate((x, y), axis=0) for x, y in zip(live, opp))
        act, lp = _sample(z, u, keys)
        return (act_to_physical(act, p), act[:self.l], lp[:self.l], dense[:self.l])

    def _empty_chip(self, _chip, ticks):
        return (
            jnp.zeros((ticks, self.l, 2), jnp.int32),
            jnp.zeros((ticks, self.l, 2), jnp.float32),
            jnp.zeros((ticks, self.l, 9216), jnp.uint32),
            jnp.zeros((ticks, self.l, STRIDE_U32), jnp.uint32),
            jnp.zeros((ticks, 2 * self.e - self.l, STRIDE_U32), jnp.uint32),
        )

    def _act_and_record(self, ring, t, pa, frozen, u, dense, p, keys, which, opp_temp):
        physical, act, lp, oracle = self._actor(pa, frozen, u, dense, p, keys, which, opp_temp)
        rows = (act, lp, oracle.reshape(self.l, 9216), u[:self.l], u[self.l:])
        return physical, tuple(lax.dynamic_update_slice(buf, row[None], (t,) + (0,) * row.ndim)
                               for buf, row in zip(ring, rows, strict=True))

    def _opponents(self, bank, oid):
        lo, hi = oid.min(axis=1), oid.max(axis=1)
        which = oid != lo[:, None]
        if np.any(lo < 0) or np.any(which & (oid != hi[:, None])):
            raise ValueError("invalid active frozen group")
        which = which.astype(np.int32)
        if self.sequential:
            return [(self.league.weights(a),) if a == b
                    else (self.league.weights(a), self.league.weights(b))
                    for a, b in zip(lo, hi)], which
        keys = (tuple(lo),) if np.array_equal(lo, hi) else (tuple(lo), tuple(hi))
        with self._op_lock:
            self._bank_keys[bank] = keys
            active = set(keys + self._bank_keys[1 - bank])
            for key in self._frozen.keys() - active:
                del self._frozen[key]
            for key in keys:
                if key not in self._frozen:
                    trees = [self.league.weights(x) for x in key]
                    self._frozen[key] = jax.tree_util.tree_map(
                        lambda *leaves: self._shard(np.stack(leaves)), *trees)
            res = tuple(self._frozen[key] for key in keys)
        return res, which

    def _critic_chunk(self, pc, u, z, b, draw):
        def infer(args):
            pair = contracts.decode_critic_pair(*args, self.static)
            long, short, _, base, scale = critic_forward(pc, pair, self.cfg, use_bf16=self.bf16)
            return decode_values(long, short, base, scale)
        return lax.map(infer, (u, z, b, draw))

    def _critic_from_ring(self, pc, packets, start, z, b, draw):
        chunks = [lax.dynamic_slice_in_dim(x, start, z.shape[0], axis=0) for x in packets]
        return self._critic_chunk(pc, jnp.concatenate(chunks, axis=1), z, b, draw)

    def critic_old_batched(self, pc, r, tail, *, packets=None):
        values = []
        for batch in (r, tail):
            c_sz, t_sz, e_sz = batch["packed"].shape[0], batch["packed"].shape[1], self.e
            z0 = np.zeros((c_sz, t_sz, e_sz), np.float32)
            d0 = np.full((c_sz, t_sz, e_sz), 0.015, np.float32)
            v, vs = [], []
            for start in range(0, t_sz, self.k):
                stop = min(t_sz, start + self.k)
                a = (batch["packed"][:, start:stop], z0[:, start:stop], z0[:, start:stop], d0[:, start:stop])
                if self.sequential:
                    out = [self._value(pc, *(x[c] for x in a)) for c in range(C)]
                    x, y = (np.stack(col) for col in zip(*out))
                elif packets is not None and batch is r:
                    x, y = self._value_ring(pc, packets, np.int32(start),
                                            *(self._shard(x) for x in a[1:]))
                else:
                    x, y = self._value(pc, *(self._shard(x) for x in a))
                v.append(x)
                vs.append(y)
            values.extend(np.concatenate([np.asarray(x) for x in side], axis=1) for side in (v, vs))
        if not all(np.isfinite(x).all() for x in values):
            raise FloatingPointError("nonfinite frozen value")
        r["v"], r["vs"], r["tail_v"], r["tail_vs"] = values

    def _drain(self, bank, events):
        slot = self._banks[bank]
        t = slot.pending
        if t is None:
            return
        slot.pending = None
        new = slot.env.wait_step_v4()
        info = events[t]
        m = _transition(new, _root_fault(slot.current, self.e), info["first_side"])
        _check_clock(new, m["next_tick"])
        info.update(m)
        self.league.advance(bank, slot.env, new.meta["done"], new.meta["winner"],
                            m["fault"].reshape(-1), new.accepted)
        slot.cols.advance(self.league.active[bank], new.meta["done"])
        self.clocks[bank] += 1
        slot.spare, slot.current = slot.current, new

    def rollout(self, state, T):
        if T <= 0 or T % 2:
            raise ValueError("two banks require an even, positive T")
        if self._poisoned:
            raise RuntimeError("uncommitted collection, must restore")
        self.precompile()
        self._poisoned = True
        start = perf_counter()
        shape = (C, T, 2 * self.e, STRIDE_U32)
        if self.sequential:
            packed = np.empty(shape, np.uint32)
            ring = (np.empty((C, T, self.l, 2), np.int32),
                    np.empty((C, T, self.l, 2), np.float32),
                    np.empty((C, T, self.l, 4, 576, 4), np.uint32))
        else:
            slot_idx = self._packed_slot
            self._packed_slot ^= 1
            packed = self._packed_pool[slot_idx]
            if packed is None or packed.shape != shape:
                packed = np.empty(shape, np.uint32)
                self._packed_pool[slot_idx] = packed
            ring = self._empty(np.arange(C, dtype=np.int32), int(T))
        for bank, slot in enumerate(self._banks):
            specs = self.league.active[bank]
            if slot.cols is None or slot.cols.specs is not specs:
                slot.cols = _SpecColumns(specs, self.e)
        sizes = Counter()
        stats = np.zeros(8, np.int64)
        old_hits = self._hits.copy()
        q = self.e // 2
        pa = state["actor"]["p"]

        if self.sequential:
            events = []
            for t in range(T):
                bank = t % 2
                self._drain(bank, events)
                slot = self._banks[bank]
                batch = slot.current
                if batch.cap not in self._verified and batch.stats[3] and not batch.fault.any():
                    self.metrics["wire_live_cards"] = max(self.metrics["wire_live_cards"], self.verify_wire(bank))
                self._hits[batch.cap] += 1
                sizes["h2d"] += batch.oracle.nbytes + batch.packed.nbytes
                stats += batch.stats
                info = dict(slot.cols.fields)
                events.append(info)
                u = packed[:, t]
                u[:] = batch.packed.reshape(u.shape)
                keys = action_keys(self.seed, bank, info["episode_id"], info["decision_index"])
                frozen, which = self._opponents(bank, info["oid"][:, q:])
                temp = info["opp_temp"][:, q:]
                dense = self._expand(u, batch.oracle)
                outputs = [self._act(pa, frozen[c], u[c], dense[c], info["first_side"][c], keys[c], which[c], temp[c])
                           for c in range(C)]
                for c, (_, act, lp, oracle) in enumerate(outputs):
                    ring[0][c, t], ring[1][c, t], ring[2][c, t] = act, lp, oracle
                wire = np.stack([a[0] for a in outputs])
                sizes["d2h"] += wire.nbytes
                columns = tuple(np.ascontiguousarray(wire[:, side, :, col]).reshape(-1)
                                for side in range(2) for col in range(2))
                slot.env.step_async_v4(*columns, **self._opts(bank, offset=1), out=slot.spare)
                slot.pending = t
            for bank in range(2):
                self._drain(bank, events)
        else:
            events = [None] * T

            def _prep_bank(bank):
                slot = self._banks[bank]
                batch = slot.current
                info = dict(slot.cols.fields)
                keys = action_keys(self.seed, bank, info["episode_id"], info["decision_index"])
                frozen, which = self._opponents(bank, info["oid"][:, q:])
                temp = info["opp_temp"][:, q:]
                if self._last_which[bank] is None or not np.array_equal(which, self._last_which[bank]):
                    self._last_which[bank] = which.copy()
                    self._dev_which[bank] = self._shard(which)
                if self._last_temp[bank] is None or not np.array_equal(temp, self._last_temp[bank]):
                    self._last_temp[bank] = temp.copy()
                    self._dev_temp[bank] = self._shard(temp)
                du = self._shard(batch.packed.reshape(C, 2 * self.e, STRIDE_U32))
                dh = self._shard(batch.oracle)
                dk = self._shard(keys)
                batch.hold_until_ready(du, dh)
                return batch, info, frozen, du, dh, dk, self._dev_which[bank], self._dev_temp[bank]

            def _drain_and_prep(bank, do_prep):
                self._drain(bank, events)
                return _prep_bank(bank) if do_prep else None

            futs = [self._bg.submit(_prep_bank, 0), self._bg.submit(_prep_bank, 1)]
            try:
                for t in range(T):
                    bank = t % 2
                    slot = self._banks[bank]
                    batch, info, frozen, du, dh, dk, dw, dt = futs[bank].result()
                    futs[bank] = None
                    if batch.cap not in self._verified and batch.stats[3] and not batch.fault.any():
                        self.metrics["wire_live_cards"] = max(self.metrics["wire_live_cards"], self.verify_wire(bank))
                    self._hits[batch.cap] += 1
                    sizes["h2d"] += batch.oracle.nbytes + batch.packed.nbytes
                    stats += batch.stats
                    events[t] = info
                    dense = self._expand(du, dh)
                    physical, ring = self._record(
                        ring, np.int32(t), pa, frozen, du, dense, self._p_dev, dk, dw, dt)
                    u = packed[:, t]
                    u[:] = batch.packed.reshape(u.shape)
                    wire = np.asarray(physical)
                    sizes["d2h"] += wire.nbytes
                    columns = tuple(np.ascontiguousarray(wire[:, side, :, col]).reshape(-1)
                                    for side in range(2) for col in range(2))
                    slot.env.step_async_v4(*columns, **self._opts(bank, offset=1), out=slot.spare)
                    slot.pending = t
                    futs[bank] = self._bg.submit(_drain_and_prep, bank, t + 2 < T)
                for bank in range(2):
                    if futs[bank] is not None:
                        futs[bank].result()
                        futs[bank] = None
            finally:
                for bank in range(2):
                    if futs[bank] is not None:
                        try:
                            futs[bank].result()
                        except BaseException:
                            pass
                        futs[bank] = None
        collect_time = perf_counter() - start

        out = {key: np.stack([ev[key] for ev in events], 1) for key in events[0]}
        out["packed"] = packed
        out["actions"], out["old_logp"], out["oracle"] = ring[:3]
        packets = None
        if not self.sequential:
            packets = ring[3:]
            out["actor_packed"] = packets[0]
            out["critic_packets"] = packets
        tail = dict(packed=np.stack([s.current.packed.reshape(C, 2 * self.e, -1)
                                     for s in self._banks], 1))
        critic_start = perf_counter()
        self.critic_old_batched(state["critic"]["p"], out, tail, packets=packets)
        out["action_info"] = packed[:, :, :self.l, 176:187:10].copy()
        # Extract BF16 hand costs (hand tokens 1..4, col 0 = low half of word 384+32*slot)
        out["hand_cost_u16"] = (packed[:, :, :self.l, 384 + 32:384 + 32 * 5:32] & np.uint32(0xffff)).astype(np.uint16).copy()
        jax.block_until_ready((out["actions"], out["old_logp"], out["oracle"], out.get("actor_packed")))
        self.metrics.update(
            collect_s=collect_time, critic_old_s=perf_counter() - critic_start,
            action_bytes=sizes["d2h"], action_bytes_per_step=sizes["d2h"] // T,
            observation_bytes=sizes["h2d"], bucket_hits=dict(self._hits),
            bucket_update_hits=dict(self._hits - old_hits), clocks=list(self.clocks),
            verified_caps=sorted(self._verified), frozen_cache_entries=len(self._frozen),
            device_ring_bytes_per_chip=0 if self.sequential else sum(x.nbytes for x in ring) // C,
            faults=int(np.count_nonzero(out["fault"])), refused=int((~out["accepted"]).sum()),
            done=int(out["done"].sum()), cards=int(stats[3]), oracle_nz=int(stats[0]),
            entity_overflow=int(stats[6]),
            ghost_drop=int(np.count_nonzero(out["action_info"][..., 0] & (1 << 18))),
        )
        self._poisoned = False
        return out
