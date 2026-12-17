"""Four-device Single Joint PPO, 1-epoch DualLane Critic and post-PPO PPG learner."""
from __future__ import annotations

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from . import ppo
from .config import STRIDE_U32
from .contracts import decode_actor_public, decode_critic_pair, legal_masks

DP = "learner_chip"
TM = jax.tree.map
PROBE_FIELDS = ("packed", "oracle", "actions", "old_logp", "valid")
PPO_FIELDS = (*PROBE_FIELDS, "adv", "g")
PPO_COUNT_FIELDS = ("packed", "actions", "valid")
PPG_COUNT_FIELDS = (*PPO_COUNT_FIELDS, "wdl_valid", "delta_valid", "spatial_valid")
CRITIC_COUNT_FIELDS = ("valid", "short_valid", "wdl_valid", "is_replay")
CRITIC_AUX_KEYS = ("packets", "replay_patch")


def _norm(g):
    return jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).sum() for x in jax.tree.leaves(g)))


def _adamw_with_norm(state, grads, lr, *, wd=1.e-4, clip=2.0):
    gnorm = _norm(grads)
    factor = jnp.minimum(1.0, clip / jnp.maximum(gnorm, 1.e-12))
    g = TM(lambda x: x * factor, grads)
    t = state["t"] + 1
    m = TM(lambda x, y: 0.9 * x + 0.1 * y, state["m"], g)
    v = TM(lambda x, y: 0.99 * x + 0.01 * jnp.square(y), state["v"], g)
    bc1, bc2 = 1.0 - 0.9 ** t.astype(jnp.float32), 1.0 - 0.99 ** t.astype(jnp.float32)

    def step(x, mm, vv):
        direction = (mm / bc1) / (jnp.sqrt(vv / bc2) + 1.e-7)
        return x - lr * (direction + wd * x)

    return dict(p=TM(step, state["p"], m, v), m=m, v=v, t=t), gnorm


def _ev(moments):
    n, sy, sy2, se, se2 = np.asarray(moments, np.float64)
    if not n:
        return 0.0
    var_y = max(sy2 / n - (sy / n) ** 2, 1.e-6)
    var_e = max(se2 / n - (se / n) ** 2, 0.0)
    return float(1.0 - var_e / var_y)


def _sum(x, axis):
    return x if axis is None else lax.psum(x, axis)


def normalize_advantages(adv, valid, packed, axis=DP):
    free = valid.astype(bool) & legal_masks(packed)[0].any(-1)
    count = _sum(free.sum(dtype=jnp.float32), axis)
    den = jnp.maximum(count, 1.0)
    mu = _sum(jnp.where(free, adv, 0.0).sum(), axis) / den
    centered = jnp.where(free, adv - mu, 0.0)
    sd = jnp.sqrt(_sum(jnp.square(centered).sum(), axis) / den)
    return lax.stop_gradient(centered / jnp.maximum(sd, 0.02)), jnp.stack((count, mu, sd))


def _finite(tree):
    checks = [jnp.isfinite(x).all() for x in jax.tree.leaves(tree)
              if jnp.issubdtype(x.dtype, jnp.inexact)]
    return jnp.stack(checks).all() if checks else jnp.bool_(True)


def _actor_forward(p, batch, cfg, static, bf16):
    from .model import actor_forward
    public = decode_actor_public(batch["packed"], batch["oracle"], static)
    return actor_forward(p, public, cfg, use_bf16=bf16)


def _critic_forward(p, batch, cfg, static, bf16):
    from .critic import critic_forward
    pair = decode_critic_pair(batch["u"], batch["z"], batch["b"], batch["d"], static)
    return critic_forward(p, pair, cfg, use_bf16=bf16)


def _ppo_objective(p, batch, counts, *, cfg, static, bf16, beta_prior, beta_tile):
    logits, aux = _actor_forward(p, batch, cfg, static, bf16)
    val, stats = ppo.ppo_loss(logits, aux, batch, counts, beta_prior, beta_tile)
    bad = ~_finite((logits, aux[0], aux[3], batch["old_logp"], batch["adv"]))
    return val, dict(
        terms=stats["terms"], k3=stats["k3"], entropy=stats["h_frac"],
        bad=bad.astype(jnp.int32), h_tile_chosen=stats["h_tile_chosen"],
        actor_val_sums=stats["actor_val_sums"],
    )


def _ppg_objective(p, batch, counts, *, cfg, static, bf16):
    logits, aux = _actor_forward(p, batch, cfg, static, bf16)
    val, stats = ppo.ppg_loss(logits, aux, batch, counts, batch["anchor"])
    bad = ~_finite((logits, aux, batch["anchor"]))
    return val, dict(terms=stats["terms"], bad=bad.astype(jnp.int32))


def _critic_objective(p, batch, counts, *, cfg, static, bf16):
    pred = _critic_forward(p, batch, cfg, static, bf16)
    loss, metrics = ppo.critic_loss(pred, batch, counts)
    bad = ~_finite((pred, batch["z"], batch["b"], batch["d"]))
    return loss, dict(metrics, bad=bad.astype(jnp.int32))


def _scan_grad(loss_fn, params, batch, counts_fn, axis):
    counts = lax.stop_gradient(_sum(counts_fn(batch), axis))

    def body(acc, micro):
        (loss, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(params, micro, counts)
        return TM(jnp.add, acc, grad), (loss, metrics)

    local, (vals, records) = lax.scan(body, TM(jnp.zeros_like, params), batch)
    stats = _sum(TM(lambda x: x.sum(axis=0), records), axis)
    return _sum(local, axis), dict(stats, loss=_sum(vals.sum(), axis), counts=counts)


def _scan_grad_indexed(loss_fn, params, data, q, counts_fn, count_keys, axis, *, anchor=None):
    counts = lax.stop_gradient(_sum(counts_fn({k: data[k][q] for k in count_keys}), axis))

    def body(acc, item):
        if anchor is None:
            idx = item
            micro = TM(lambda x: lax.dynamic_index_in_dim(x, idx, axis=0, keepdims=False), data)
        else:
            idx, anc = item
            micro = dict(TM(lambda x: lax.dynamic_index_in_dim(x, idx, axis=0, keepdims=False), data),
                         anchor=anc)
        if "u" in micro and micro["u"].ndim == 3 and micro["u"].shape[0] == 2:
            micro = dict(micro, u=micro["u"].reshape(-1, STRIDE_U32))
        (loss, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(params, micro, counts)
        return TM(jnp.add, acc, grad), (loss, metrics)

    xs = q if anchor is None else (q, anchor)
    local, (vals, records) = lax.scan(body, TM(jnp.zeros_like, params), xs)
    stats = _sum(TM(lambda x: x.sum(axis=0), records), axis)
    return _sum(local, axis), dict(stats, loss=_sum(vals.sum(), axis), counts=counts)


def _validate(candidate, stats, has_signal, axis):
    ok = _finite((candidate, stats))
    if axis is not None:
        ok = lax.pmin(ok.astype(jnp.int32), axis).astype(bool)
    return dict(stats, finite=ok, has_signal=has_signal)


def _host_leaf(x):
    a = np.asarray(x.addressable_shards[0].data)[0]
    return a if a.ndim == 0 or a.flags.c_contiguous else np.ascontiguousarray(a)


def _kl_ok(k3):
    return bool(np.isfinite(k3).all() and np.all(k3 <= np.asarray(ppo.KL_LIMITS)))


def _seed(seed, purpose):
    return int(np.random.SeedSequence([int(seed), purpose]).generate_state(1, dtype=np.uint64)[0])


def _reject(state, phase, nonfinite):
    counts = dict(state["rollbacks"])
    counts[phase] += 1
    counts["nonfinite"] += int(nonfinite)
    return dict(state, rollbacks=counts)


class Learner:
    """Clean 4-chip pmap (or CPU-serial) learner with zero legacy barriers."""

    def __init__(self, cfg, static_tab, *, macro_ticks=16, total_frames=6_000_000_000,
                 critic_epochs=1, use_bf16=True, ppg_every=None, cpu_serial=False,
                 lr_scale=1.0):
        if macro_ticks < 2 or macro_ticks % 2 or critic_epochs < 1 or lr_scale <= 0:
            raise ValueError("invalid macro, epoch, or lr_scale geometry")
        self.cfg, self.K, self.epochs = cfg, int(macro_ticks), int(critic_epochs)
        self.total_frames, self.ppg_every = int(total_frames), ppg_every
        self.lr_scale = float(lr_scale)
        self.serial, self.bf16 = bool(cpu_serial), bool(use_bf16)
        self.devices = jax.local_devices()
        if len(self.devices) != 4:
            raise ValueError("training requires four local devices")
        self.static = np.asarray(static_tab, np.float32)
        self._build_kernels()

    def _build_kernels(self):
        axis = None if self.serial else DP
        kw = dict(cfg=self.cfg, static=self.static, bf16=self.bf16)

        def wrap(fn, *axes, donate=False):
            d = (0,) if donate else ()
            if self.serial:
                return jax.jit(fn, donate_argnums=d)
            return jax.pmap(fn, axis_name=DP, in_axes=axes, devices=self.devices, donate_argnums=d)

        def ppo_step(opt, batch, lr, bp, bt):
            fn = partial(_ppo_objective, **kw, beta_prior=bp, beta_tile=bt)
            grads, stats = _scan_grad(fn, opt["p"], batch, ppo.ppo_counts, axis)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            return cand, _validate(cand, stats, stats["counts"][ppo.FREE] > 0, axis)

        def ppg_step(opt, batch, lr):
            fn = partial(_ppg_objective, **kw)
            grads, stats = _scan_grad(fn, opt["p"], batch, ppo.actor_counts, axis)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            return cand, _validate(cand, stats, stats["counts"][ppo.VALID_C] > 0, axis)

        def critic_step(opt, batch, lr):
            fn = partial(_critic_objective, **kw)
            grads, stats = _scan_grad(fn, opt["p"], batch, ppo.critic_counts, axis)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            stats = _validate(cand, stats, stats["counts"][0] > 0, axis)
            ok = stats["finite"] & (stats["bad"] == 0) & stats["has_signal"]
            return TM(lambda n, o: lax.select(ok, n, o), cand, opt), stats

        def anchors(params, batch):
            def body(_, micro):
                z = _actor_forward(params, micro, **kw)[0]
                return None, ppo.logps(z, *legal_masks(micro["packed"]))
            return TM(lax.stop_gradient, lax.scan(body, None, batch)[1])

        def score(params, batch):
            cnt = _sum(ppo.ppo_counts(batch), axis)

            def body(_, micro):
                z = _actor_forward(params, micro, **kw)[0]
                lp = ppo.logps(z, *legal_masks(micro["packed"]))
                k3, h = ppo.actor_stats(lp, micro, cnt)
                bad = ~_finite((z, lp, micro["old_logp"]))
                return None, (k3, h, bad)

            k3, h, bad = _sum(TM(lambda x: x.sum(0), lax.scan(body, None, batch)[1]), axis)
            return dict(k3=k3, entropy=h, counts=cnt, bad=bad)

        def post_record(params, micro, anchor):
            z = _actor_forward(params, micro, **kw)[0]
            opt_m, tile_m = legal_masks(micro["packed"])
            lp = ppo.logps(z, opt_m, tile_m)
            sums, counts = ppo.ppg_kl_sums(anchor, lp, opt_m, tile_m, micro["valid"].astype(bool))
            return None, (sums, counts, ~_finite((z, lp, anchor)))

        def post_kl(params, batch):
            return _sum(TM(lambda x: x.sum(0), lax.scan(lambda _, m: post_record(params, m, m["anchor"]), None, batch)[1]), axis)

        def ppo_idx(opt, data, q, lr, bp, bt):
            fn = partial(_ppo_objective, **kw, beta_prior=bp, beta_tile=bt)
            grads, stats = _scan_grad_indexed(fn, opt["p"], data, q, ppo.ppo_counts, PPO_COUNT_FIELDS, axis)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            return cand, _validate(cand, stats, stats["counts"][ppo.FREE] > 0, axis)

        def ppg_idx(opt, data, anchor, q, lr):
            fn = partial(_ppg_objective, **kw)
            grads, stats = _scan_grad_indexed(fn, opt["p"], data, q, ppo.actor_counts, PPG_COUNT_FIELDS, axis, anchor=anchor)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            return cand, _validate(cand, stats, stats["counts"][ppo.VALID_C] > 0, axis)

        def critic_idx(opt, data, q, lr):
            fn = partial(_critic_objective, **kw)
            grads, stats = _scan_grad_indexed(fn, opt["p"], data, q, ppo.critic_counts, CRITIC_COUNT_FIELDS, axis)
            cand, gn = _adamw_with_norm(opt, grads, lr)
            stats["grad_norm"] = gn
            stats = _validate(cand, stats, stats["counts"][0] > 0, axis)
            ok = stats["finite"] & (stats["bad"] == 0) & stats["has_signal"]
            return TM(lambda n, o: lax.select(ok, n, o), cand, opt), stats

        def anchors_idx(params, data, q):
            def body(_, idx):
                micro = {k: lax.dynamic_index_in_dim(data[k], idx, axis=0, keepdims=False) for k in ("packed", "oracle")}
                z = _actor_forward(params, micro, **kw)[0]
                return None, ppo.logps(z, *legal_masks(micro["packed"]))
            return TM(lax.stop_gradient, lax.scan(body, None, q)[1])

        def score_idx(params, data, q):
            cnt = _sum(ppo.ppo_counts({k: data[k][q] for k in PPO_COUNT_FIELDS}), axis)

            def body(_, idx):
                micro = {k: lax.dynamic_index_in_dim(data[k], idx, axis=0, keepdims=False) for k in PROBE_FIELDS}
                z = _actor_forward(params, micro, **kw)[0]
                lp = ppo.logps(z, *legal_masks(micro["packed"]))
                k3, h = ppo.actor_stats(lp, micro, cnt)
                bad = ~_finite((z, lp, micro["old_logp"]))
                return None, (k3, h, bad)

            k3, h, bad = _sum(TM(lambda x: x.sum(0), lax.scan(body, None, q)[1]), axis)
            return dict(k3=k3, entropy=h, counts=cnt, bad=bad)

        def post_kl_idx(params, data, anchor, q):
            def body(_, item):
                idx, anc = item
                micro = {k: lax.dynamic_index_in_dim(data[k], idx, axis=0, keepdims=False)
                         for k in ("packed", "oracle", "valid")}
                return post_record(params, micro, anc)
            return _sum(TM(lambda x: x.sum(0), lax.scan(body, None, (q, anchor))[1]), axis)

        def concat_critic_u(u_l, u_s):
            t, e = u_l.shape[0], (u_l.shape[1] + u_s.shape[1]) // 2
            return jnp.concatenate((u_l, u_s), axis=1).reshape(t, 2, e, STRIDE_U32)

        def build_critic_u(u_l, u_s, pt, pe, pu):
            u = concat_critic_u(u_l, u_s)
            u = u.at[pt, 0, pe].set(pu[:, 0], mode="drop")
            return u.at[pt, 1, pe].set(pu[:, 1], mode="drop")

        self._normalize = wrap(partial(normalize_advantages, axis=axis), 0, 0, 0)
        self._copy = wrap(lambda x: TM(jnp.copy, x), 0)
        self._ppo_step = wrap(ppo_step, 0, 0, None, None, None, donate=True)
        self._ppg_step = wrap(ppg_step, 0, 0, None, donate=True)
        self._critic_step = wrap(critic_step, 0, 0, None, donate=True)
        self._anchors = wrap(anchors, 0, 0)
        self._score = wrap(score, 0, 0)
        self._post_kl = wrap(post_kl, 0, 0)
        if not self.serial:
            self._ppo_idx = wrap(ppo_idx, 0, 0, None, None, None, None, donate=True)
            self._ppg_idx = wrap(ppg_idx, 0, 0, 0, None, None, donate=True)
            self._crit_idx = wrap(critic_idx, 0, 0, None, None, donate=True)
            self._anc_idx = wrap(anchors_idx, 0, 0, None)
            self._score_idx = wrap(score_idx, 0, 0, None)
            self._post_idx = wrap(post_kl_idx, 0, 0, 0, None)
            self._concat_critic_u = wrap(concat_critic_u, 0, 0)
            self._build_critic_u = wrap(build_critic_u, 0, 0, 0, 0, 0)

    def _put(self, tree):
        return jax.device_put(tree) if self.serial else jax.device_put_replicated(tree, self.devices)

    def _read(self, tree):
        return jax.device_get(tree) if self.serial else TM(_host_leaf, tree)

    def init(self, actor, critic, seed=0):
        def opt(p):
            zeros = TM(np.zeros_like, p)
            return self._put(dict(p=p, m=zeros, v=zeros, t=np.int32(0)))
        zeros = TM(np.zeros_like, actor)
        ppg_opt = self._put(dict(m=zeros, v=zeros, t=np.int32(0)))
        st = dict(
            actor=opt(actor), critic=opt(critic), ppg_opt=ppg_opt,
            rng=int(seed), critic_rng=_seed(seed, 20), update=0, frames=0,
            rollbacks=dict(ppo=0, ppg=0, critic=0, nonfinite=0),
        )
        return dict(st, schedule=self.schedule(st))

    def schedule(self, state):
        sch = ppo.training_schedule(state["update"], state["frames"], self.total_frames)
        sch["lr"] = float(sch["lr"] * self.lr_scale)
        if self.ppg_every is not None:
            sch["ppg_every"] = int(self.ppg_every)
        return sch

    def need_aux(self, state, *, force_ppg=False):
        return force_ppg or (state["update"] + 1) % self.schedule(state)["ppg_every"] == 0

    def to_host(self, state):
        return {k: self._read(v) if k in ("actor", "critic", "ppg_opt") else v for k, v in state.items()}

    def from_host(self, state):
        res = {k: self._put(v) if k in ("actor", "critic", "ppg_opt") else v for k, v in state.items()}
        res["schedule"] = self.schedule(res)
        return res

    def export_weights(self, state):
        return self._read(state["actor"]["p"])

    def _stage(self, batch):
        if self.serial:
            return TM(np.asarray, batch)
        def place(x):
            if isinstance(x, jax.Array) and len(x.addressable_shards) == 4:
                return x
            return jax.device_put_sharded(list(x), self.devices)
        return TM(place, batch)

    def _macro_serial(self, batch, q):
        return TM(lambda x: np.ascontiguousarray(np.asarray(x)[:, q].swapaxes(0, 1)).reshape(-1, *x.shape[2:]), batch)

    def _train_critic(self, state, data, metrics, lr):
        width = self.K // 2
        records = []
        if self.serial:
            clean = {k: v for k, v in data.items() if k not in CRITIC_AUX_KEYS}
            staged = self._stage(clean)
            snapshot = self._copy(state["critic"])
            opt = self._copy(state["critic"])
            orig_rng = exact_rng = state["critic_rng"]
            for _ in range(self.epochs):
                rng = np.random.default_rng(_seed(exact_rng, 20))
                groups = np.arange(staged["valid"].shape[1]).reshape(-1, width)
                for group in rng.permutation(groups):
                    q = rng.permutation(group).astype(np.int32)
                    opt, stats = self._critic_step(opt, self._macro_serial(staged, q), np.float32(lr))
                    r = self._read(stats)
                    if not r["finite"] or r["bad"]:
                        metrics["critic_steps"] = 0
                        metrics["replay_samples"] = 0
                        return _reject(dict(state, critic=snapshot, critic_rng=orig_rng), "critic", True)
                    if not r["has_signal"]:
                        continue
                    exact_rng = _seed(exact_rng, 21)
                    metrics["critic_steps"] += 1
                    metrics["replay_samples"] += int(r["replay"])
                    records.append(r)
            state = dict(state, critic=opt, critic_rng=exact_rng)
        else:
            packets = data.get("packets")
            if packets is not None:
                scalars = {k: v for k, v in data.items() if k not in ("u", *CRITIC_AUX_KEYS)}
                staged = self._stage(scalars)
                u_l, u_s = packets
                patch = data.get("replay_patch")
                if patch is None:
                    staged["u"] = self._concat_critic_u(u_l, u_s)
                else:
                    pt, pe, pu = patch
                    staged["u"] = self._build_critic_u(
                        u_l, u_s,
                        jax.device_put_sharded(list(pt), self.devices),
                        jax.device_put_sharded(list(pe), self.devices),
                        jax.device_put_sharded(list(pu), self.devices),
                    )
            else:
                clean = {k: v for k, v in data.items() if k not in CRITIC_AUX_KEYS}
                if isinstance(clean["u"], np.ndarray):
                    clean = dict(clean, u=clean["u"].swapaxes(2, 3))
                staged = self._stage(clean)
            snapshot = self._copy(state["critic"])
            opt = self._copy(state["critic"])
            t_len = staged["valid"].shape[1]
            base_groups = np.arange(t_len).reshape(-1, width)
            crng = state["critic_rng"]
            pending = []
            lr_f32 = np.float32(lr)
            for _ in range(self.epochs):
                rng = np.random.default_rng(_seed(crng, 20))
                for group in rng.permutation(base_groups):
                    q = rng.permutation(group).astype(np.int32)
                    opt, stats = self._crit_idx(opt, staged, q, lr_f32)
                    pending.append(stats)
                for _ in range(len(base_groups)):
                    crng = _seed(crng, 21)
            exact_rng = state["critic_rng"]
            for raw in pending:
                r = self._read(raw)
                if not r["finite"] or r["bad"]:
                    metrics["critic_steps"] = 0
                    metrics["replay_samples"] = 0
                    return _reject(dict(state, critic=snapshot), "critic", True)
                if not r["has_signal"]:
                    continue
                exact_rng = _seed(exact_rng, 21)
                metrics["critic_steps"] += 1
                metrics["replay_samples"] += int(r["replay"])
                records.append(r)
            state = dict(state, critic=opt, critic_rng=exact_rng)
        if records:
            metrics["critic_loss"] = np.mean([[r[k] for k in ("long", "short", "wdl")] for r in records], axis=0).tolist()
            for i, key in enumerate(("online_long", "replay_long", "online_wdl", "replay_wdl"), 3):
                n = np.asarray([r["counts"][i] for r in records], np.float64)
                metrics["critic_" + key] = float(np.sum(n * [r[key] for r in records]) / max(n.sum(), 1.0))
            metrics["critic_online_ev"] = _ev(np.sum([r["online_ev_sums"] for r in records], axis=0, dtype=np.float64))
        return state

    def _train_ppo(self, state, staged, groups, sch, metrics):
        weighted = np.zeros(3)
        multi = np.zeros(3)
        prefix_k3, grad_norms, terms = [], [], []
        actor_sums = np.zeros(5)
        chosen_tot = chosen_cnt = 0.0
        lr_f32 = np.float32(sch["lr"])
        bp_f32 = np.float32(sch["beta_prior"])
        bt_f32 = np.float32(sch["beta_tile"])
        policy = {k: staged[k] for k in PPO_FIELDS}
        probes = {k: staged[k] for k in PROBE_FIELDS}
        total_items = len(groups)
        for index, q in enumerate(groups):
            q_i32 = np.asarray(q, np.int32)
            if self.serial:
                batch = self._macro_serial(policy, q_i32)
                opt, raw = self._ppo_step(self._copy(state["actor"]), batch, lr_f32, bp_f32, bt_f32)
            else:
                opt, raw = self._ppo_idx(self._copy(state["actor"]), policy, q_i32, lr_f32, bp_f32, bt_f32)
            r = self._read(raw)
            if not r["finite"] or r["bad"]:
                state = _reject(state, "ppo", True)
                break
            if not r["has_signal"]:
                continue
            if not _kl_ok(r["k3"]):
                metrics["ppo_rejected_k3"] = r["k3"].tolist()
                state = _reject(state, "ppo", False)
                break
            k3 = r["k3"]
            if index + 1 == total_items or np.any(k3 >= 0.75 * np.asarray(ppo.KL_LIMITS)):
                post = (self._read(self._score(opt["p"], self._macro_serial(probes, q_i32)))
                        if self.serial else self._read(self._score_idx(opt["p"], probes, q_i32)))
                finite = not post["bad"] and np.isfinite(post["k3"]).all()
                if not finite or not _kl_ok(post["k3"]):
                    metrics["ppo_rejected_k3"] = post["k3"].tolist() if finite else None
                    state = _reject(state, "ppo", not finite)
                    break
                k3 = np.maximum(k3, post["k3"])
            state = dict(state, actor=opt, rng=_seed(state["rng"], 11))
            terms.append(r["terms"])
            prefix_k3.append(k3)
            grad_norms.append(float(r["grad_norm"]))
            actor_sums += r["actor_val_sums"]
            cn = float(r["counts"][ppo.CHOSEN_MULTI_TILE])
            chosen_tot += float(r["h_tile_chosen"]) * cn
            chosen_cnt += cn
            m = np.array([r["counts"][ppo.FREE], r["counts"][ppo.PLAY_MULTI_OPT], r["counts"][ppo.LEGAL_MULTI_TILE]])
            weighted += r["entropy"] * m
            multi += m
            metrics["actor_steps"] += 1
        if prefix_k3:
            h = weighted / np.maximum(multi, 1.0)
            t_mean = np.mean(terms, axis=0)
            metrics.update(
                actor_val_ev=_ev(actor_sums),
                grad_norm_mean=float(np.mean(grad_norms)),
                grad_norm_max=max(grad_norms),
                h_tile_chosen=chosen_tot / max(chosen_cnt, 1.0),
                h_frac=h.tolist(),
                ppo_terms=t_mean.tolist(),
                kl_prior=float(t_mean[1]),
                k3_max=np.max(prefix_k3, axis=0).tolist(),
            )
        return state

    def _train_ppg(self, state, staged, groups, sch, metrics):
        snapshot = state
        metrics["ppg_attempted"] = True
        anc_in = {k: staged[k] for k in ("packed", "oracle")}
        items = [np.asarray(q, np.int32) for q in groups]
        if self.serial:
            anchors = [self._anchors(snapshot["actor"]["p"], self._macro_serial(anc_in, q)) for q in items]
        else:
            anchors = [self._anc_idx(snapshot["actor"]["p"], anc_in, q) for q in items]
        jax.block_until_ready(anchors)
        terms = []
        lr_f32 = np.float32(sch["lr"])
        for q, anchor in zip(items, anchors):
            opt = self._copy(dict(p=state["actor"]["p"], **state["ppg_opt"]))
            if self.serial:
                batch = dict(self._macro_serial(staged, q), anchor=anchor)
                opt, raw = self._ppg_step(opt, batch, lr_f32)
            else:
                opt, raw = self._ppg_idx(opt, staged, anchor, q, lr_f32)
            r = self._read(raw)
            if not r["finite"] or r["bad"]:
                return _reject(snapshot, "ppg", True)
            if not r["has_signal"]:
                continue
            state = dict(
                state,
                actor=dict(state["actor"], p=opt["p"]),
                ppg_opt={k: opt[k] for k in ("m", "v", "t")},
                rng=_seed(state["rng"], 12),
            )
            terms.append(r["terms"])
        p = state["actor"]["p"]
        post_in = {k: staged[k] for k in ("packed", "oracle", "valid")}
        if self.serial:
            pending = [self._post_kl(p, dict(self._macro_serial(post_in, q), anchor=anc))
                       for q, anc in zip(items, anchors)]
        else:
            pending = [self._post_idx(p, post_in, anc, q) for q, anc in zip(items, anchors)]
        total, count = np.zeros(2), np.zeros(2)
        for raw in pending:
            sums, n, bad = self._read(raw)
            if bad or not np.isfinite(sums).all():
                return _reject(snapshot, "ppg", True)
            total += sums
            count += n
        heads = total / np.maximum(count, 1.0)
        metrics["ppg_kl_heads"] = heads.tolist()
        metrics["ppg_kl"] = float(heads[0] + 0.5 * heads[1])
        if np.any(heads > np.asarray(ppo.PPG_KL_LIMITS)):
            return _reject(snapshot, "ppg", False)
        metrics["ppg_steps"] = len(terms)
        if terms:
            metrics["ppg_terms"] = np.mean(terms, axis=0).tolist()
        return state

    def update(self, state, actor_batch, critic_batch, *, force_ppg=False):
        c, t, _ = actor_batch["valid"].shape
        if c != 4 or t <= 0 or t % self.K:
            raise ValueError("expected four chips with aligned whole macro batches")
        sch = self.schedule(state)
        before = state["rollbacks"]
        metrics = dict(
            actor_steps=0, critic_steps=0, ppg_steps=0, ppg_attempted=False,
            ppg_kl=0.0, ppg_kl_heads=[0.0, 0.0], grad_norm_mean=0.0, grad_norm_max=0.0,
            actor_val_ev=0.0, critic_online_long=0.0, critic_replay_long=0.0,
            critic_online_wdl=0.0, critic_replay_wdl=0.0, critic_online_ev=0.0,
            h_tile_chosen=0.0, replay_samples=0, h_frac=[0.0, 0.0, 0.0],
            kl_prior=0.0, lr=sch["lr"], beta_prior=sch["beta_prior"],
            beta_tile=sch["beta_tile"], stage=sch["stage"],
        )
        need_aux = self.need_aux(state, force_ppg=force_ppg)
        staged = self._stage(actor_batch)
        adv, moments = self._normalize(staged["adv"], staged["valid"], staged["packed"])
        staged["adv"] = adv
        rng = np.random.default_rng(_seed(state["rng"], 10))
        groups = np.stack([rng.permutation(g) for g in rng.permutation(np.arange(t).reshape(-1, self.K))])

        # Check mb0_k3 == 0 invariant on first microbatch
        probes = {k: staged[k] for k in PROBE_FIELDS}
        q0 = np.asarray(groups[0, :1], np.int32)
        init_sc = (self._read(self._score(state["actor"]["p"], self._macro_serial(probes, q0)))
                   if self.serial else self._read(self._score_idx(state["actor"]["p"], probes, q0)))
        metrics["mb0_k3"] = init_sc["k3"].tolist()
        metrics["adv_moments"] = np.asarray(self._read(moments)).tolist()
        if init_sc["bad"] or not np.isfinite(init_sc["k3"]).all():
            state = _reject(state, "ppo", True)
        else:
            state = self._train_ppo(state, staged, groups, sch, metrics)
            if need_aux and metrics["actor_steps"] > 0:
                state = self._train_ppg(state, staged, groups, sch, metrics)
        state = self._train_critic(state, critic_batch, metrics, 2.0 * sch["lr"])
        valid_frames = int(np.asarray(actor_batch["valid"]).sum())
        state = dict(state, update=state["update"] + 1, frames=state["frames"] + valid_frames)
        state["schedule"] = self.schedule(state)
        metrics["rollback"] = {k: state["rollbacks"][k] - before[k] for k in before}
        metrics["frames"] = state["frames"]
        metrics["update"] = state["update"]
        return state, metrics
