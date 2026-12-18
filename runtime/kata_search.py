"""Public, policy-guided forward search for CR-Kata-v2."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
import math
import threading
import time

import numpy as np
import torch

from . import apex18m_decision as policy
from .apex18m_torch import Apex18MActor, init_seat_rng
from .public_tree import PublicTables, PublicTree
from .search_inference import Forward, GraphBuckets, baseline, load_value

_X = np.arange(576, dtype=np.int32) % 18
_Y = np.arange(576, dtype=np.int32) // 18
_DISTANCE = (_X[:, None] - _X) ** 2 + (_Y[:, None] - _Y) ** 2
_REPEL = np.exp(-0.35 * _DISTANCE).astype(np.float32)


@dataclass(frozen=True)
class SearchConfig:
    """Maximum neural evaluations after the root policy, and a decision deadline.

    The root sampler chooses when to play. Budgets below two keep its move.
    Once the opposing deck has been seen, each surviving reply branch costs
    one policy and one additional leaf evaluation from the same budget.

    deep enables three levels. With q_filter the budget includes small
    action-value rows. compact_replies uses small reply scores as well.
    SearchSeat.last_fast counts the compact rows within last_evals. A time
    limit or too few legal options can leave part of the budget unused.
    """
    evals: int | None = 16
    ticks: int = 35
    card_prior: float = .038
    tile_prior: float = .018
    diversity: float = 1.05
    margin: float = 2.4
    wait: float = -1.
    time_ms: float = 205.
    replies: int = 4
    reply_gate: float = -2.4
    reply_weight: float = .55
    self_followup: bool = False
    reply_ticks: int = 35
    deep: bool = False
    fast_fp16: bool = False
    continuation_weight: float = .35
    q_filter: bool = False
    compact_replies: bool = False

    @classmethod
    def adaptive(cls, time_ms=250., **kwargs):
        """Spend wall time on full Apex batches. No per-decision row cap."""
        return cls(evals=None, time_ms=time_ms, **kwargs)

    @property
    def uses_tree(self):
        return self.evals is None or self.evals >= 2

    def limited(self, evals, time_ms):
        """A caller may reduce the time or request a one-turn fixed cap."""
        cfg = replace(self, evals=self.evals if evals is None else evals,
                      time_ms=self.time_ms if time_ms is None else time_ms)
        if cfg.time_ms > self.time_ms or (self.evals is not None and cfg.evals > self.evals):
            raise ValueError("Per-turn settings cannot raise the configured limits")
        return cfg

    def __post_init__(self):
        if self.evals is not None and (type(self.evals) is not int or not 0 <= self.evals <= 4096):
            raise ValueError("evals must be None or an integer in [0,4096]")
        if any(type(t) is not int or not 1 <= t <= 240 for t in (self.ticks, self.reply_ticks)):
            raise ValueError("ticks and reply_ticks must be integers in [1,240]")
        if type(self.self_followup) is not bool:
            raise ValueError("self_followup must be a boolean")
        if type(self.deep) is not bool or type(self.fast_fp16) is not bool:
            raise ValueError("deep and fast_fp16 must be booleans")
        if self.evals is None:
            if self.q_filter or self.compact_replies:
                raise ValueError("Time-only search uses full Apex evaluations")
            object.__setattr__(self, "deep", True)
        elif self.deep and self.evals > 128:
            raise ValueError("Deep mode supports at most 128 evaluations")
        if type(self.q_filter) is not bool or self.q_filter and not self.deep:
            raise ValueError("The Q filter requires deep search")
        if type(self.compact_replies) is not bool or self.compact_replies and not self.q_filter:
            raise ValueError("Compact replies require the Q filter")
        if not 0 <= self.continuation_weight <= 1:
            raise ValueError("Invalid continuation weight")
        if not 0 < self.time_ms <= 250:
            raise ValueError("time_ms must be in (0,250]")
        if (type(self.replies) is not int or not 0 <= self.replies <= 64 or
                not 0 <= self.reply_weight <= 1):
            raise ValueError("Invalid reply budget or weight")
        if not all(type(x) in (bool, int, float) and math.isfinite(x)
                   for k, x in vars(self).items() if k != "evals"):
            raise ValueError("Nonfinite search parameter")


@dataclass
class Plan:
    actions: np.ndarray
    priors: np.ndarray
    fallback: tuple[int, int]
    replies: int = 0
    self_followup: bool = False
    extra: int = 0

    def scores(self, values, statuses):
        n = len(statuses)
        utility = np.arctanh(np.clip(.97 * values, -.97, .97))
        scores = utility + self.priors[:n]
        scores[statuses == 1] = 10. + self.priors[:n][statuses == 1] * .01
        scores[statuses == 2] = -10. + self.priors[:n][statuses == 2] * .01
        scores[statuses == 3] = 0.
        scores[(statuses < 0) | ~np.isfinite(scores)] = -np.inf
        return scores

    def select(self, values, statuses):
        if len(statuses) < 2 or statuses[0] < 0:
            return self.fallback
        scores = self.scores(values, statuses)
        best = int(np.argmax(scores))
        return int(self.actions[best, 0]), int(self.actions[best, 1])

    def shortlist(self, values, statuses):
        if self.replies < 2 or np.any(statuses == 1) or len(statuses) != len(self.actions):
            return None
        idx = np.argsort(-self.scores(values, statuses), kind="stable")[:self.replies]
        return idx if len(idx) >= 2 and np.all(statuses[idx] == 0) else None

    def combine(self, idx, first, second, status, cfg):
        before = np.arctanh(np.clip(.97 * first[idx], -.97, .97))
        after = np.arctanh(np.clip(.97 * second, -.97, .97))
        joint = np.tanh(before + cfg.reply_weight * (after-before)) / .97
        narrowed = Plan(self.actions[idx], self.priors[idx], tuple(map(int, self.actions[idx[0], :2])))
        return narrowed.select(joint, status)


def placements(w, e, act, tile, legal, cells, fallback, cfg, finish=2):
    """Lazy, unique root actions in policy order, with the released move first."""
    a, pos = fallback
    if not a:
        return
    if finish and policy._finish(w, e, tile, legal, cells, finish) is not None:
        return
    best = float(act[1:][legal].max())
    options = [int(i)+1 for i in np.flatnonzero(legal) if
               (i+1 == a or cfg.margin > 0 and act[i+1] >= best - cfg.margin)]
    proposals = np.full((6, 576), -np.inf, np.float32)
    scores = np.full_like(proposals, -np.inf)
    for opt in options:
        delta = float(act[opt]) - best
        k = opt - 1
        if k < 4:
            where = cells[k]
            logits = tile[k, where]
            rel = logits - logits.max()
            proposals[k, where] = rel + 1.15 * delta
            scores[k, where] = cfg.tile_prior * rel + cfg.card_prior * delta
        else:
            proposals[k, 0] = 1.15 * delta
            scores[k, 0] = cfg.card_prior * delta
    # Never withhold a deployment that would leak elixir or is covering
    # imminent tower damage. The default preserves the released play gate.
    allow_wait = (cfg.wait >= 0 and int(w[186]) < 90000 and
                  all(policy._feature(w, 0, j) == 0 for j in (28, 29, 30)))
    k = a-1
    while True:
        yield (k+1, pos, cfg.ticks), float(scores[k, pos])
        if allow_wait:
            yield (0, 0, cfg.ticks), -cfg.wait
            allow_wait = False
        proposals[k] -= cfg.diversity * _REPEL[pos]
        proposals[k, pos] = -np.inf
        k, pos = divmod(int(proposals.argmax()), 576)
        if not np.isfinite(proposals[k, pos]):
            break


def propose(w, e, act, tile, legal, cells, fallback, cfg, finish=2, *, revealed=False):
    """Build the fixed-budget prefix of the same ordered proposal stream."""
    if cfg.evals is None:
        raise ValueError("Use the timed search loop for unbounded proposals")
    if cfg.evals < 2 or not fallback[0]:
        return None
    own = bool(cfg.self_followup and not revealed)
    replies = min(cfg.evals // 4, cfg.replies) if (revealed or own) else 0
    replies = replies if replies >= 2 else 0
    stream = placements(w, e, act, tile, legal, cells, fallback, cfg, finish)
    pairs = list(islice(stream, cfg.evals - 2 * replies))
    if len(pairs) < 2:
        return None
    choices, priors = zip(*pairs)
    return Plan(np.asarray(choices, np.int32), np.asarray(priors, np.float32), fallback, replies, own)


def _responses(words, act, tile, cfg):
    """Most likely legal reply on a hypothetical board made entirely from public history."""
    out = np.zeros((len(words), 3), dtype=np.int32)
    out[:, 2] = cfg.reply_ticks
    for j, w in enumerate(words):
        slots = np.flatnonzero((int(w[176]) >> np.arange(6)) & 1)
        if not len(slots):
            continue
        z = act[j, slots+1]
        if np.logaddexp.reduce(z) - act[j, 0] < cfg.reply_gate:
            continue
        k = int(slots[z.argmax()])
        out[j, 0] = k + 1
        if k < 4:
            cells = np.unpackbits(w[104+k*18:122+k*18].view(np.uint8), bitorder="little")
            out[j, 1] = np.where(cells, tile[j, k], -np.inf).argmax()
    return out


def evaluate_many(value, trees, plans, executor=None, *, actor=None, cfg=None):
    """Batch independent trees across games. No game has access to the other seat."""
    jobs = [(tree, plan) for tree, plan in zip(trees, plans)]
    def expand(job):
        tree, plan = job
        return tree.expand(plan.actions)
    leaves = list(map(expand, jobs) if executor is None else executor.map(expand, jobs))
    words = np.concatenate([w for w, _ in leaves])
    values = value(words)
    off = 0
    for tree, plan, (w, status) in zip(trees, plans, leaves):
        v = values[off:off+len(w)]
        move = plan.select(v, status)
        idx = plan.shortlist(v, status)
        if idx is not None:
            actions = plan.actions[idx]
            view, code, oracle = tree.expand(actions, forecast=True, self_followup=plan.self_followup)
            if not code.any():
                response = _responses(view, *actor(view, oracle), cfg)
                later, final = tree.expand(actions, responses=response, self_followup=plan.self_followup)
                move = plan.combine(idx, v, value(later), final, cfg)
                plan.extra = 2 * len(view)
        yield move, v, status
        off += len(w)



class SearchEngine:
    """Load once. Create one SearchSeat per live game."""

    def __init__(self, config=SearchConfig(), *, device=None, batch=1, graph=True,
                 fast_bf16=False, settings=None, sim_workers=1):
        from .search_inference import NetworkQueue
        if type(batch) is not int or batch < 1:
            raise ValueError("batch must be positive")
        if type(sim_workers) is not int or not 1 <= sim_workers <= 8:
            raise ValueError("sim_workers must be an integer in [1,8]")
        self.sim_workers = sim_workers
        path, gate = baseline()
        self.config = config
        self.action_value = None
        if config.q_filter:
            from .action_value import ActionValue
            self.action_value = ActionValue()
        self.reply_ranker = None
        if config.compact_replies:
            from .action_value import ReplyRanker
            self.reply_ranker = ReplyRanker()
        self.settings = settings or gate
        self._sample_lock = threading.Lock() if batch > 1 else None
        actor = Apex18MActor(path, device=device, fast_bf16=fast_bf16, fast_fp16=config.fast_fp16)
        cuda = actor.device.type == "cuda"
        self.device = str(actor.device)
        self.tables = PublicTables() if config.uses_tree else None
        if config.deep and self.tables and not hasattr(self.tables.lib, "beam"):
            raise RuntimeError("Rebuild libcrsearch for multi-layer search")
        # These sizes bound one inference submission, never the number of
        # batches a time-controlled decision can complete.
        batch_cap = config.evals if config.evals is not None else 128
        self.chunk = min(batch_cap, 32 if cuda else 8)
        if batch > 1:
            # Concurrent matches can share a leaf inference. Give every seat
            # an early choice between a few moves before trying a wider batch.
            self.chunk = min(self.chunk, 4)
        leaf_width = max(self.chunk, min(32, batch))
        root_width = max(batch, min(config.replies, batch_cap // 4, 8))
        if config.deep and cuda:
            self.chunk = min(32, batch_cap)
            leaf_width = max(self.chunk, batch)
            root_width = max(batch, batch_cap // 8)
        root = Forward(actor, root_width if graph and cuda else 0)
        value = None
        if self.tables:
            value = Forward(load_value(device, fast_bf16=fast_bf16, fast_fp16=config.fast_fp16),
                            leaf_width if graph and cuda else 0, value=True)
        # Capture before serving any game; runtime budgets start at act().
        w = np.zeros((1, 3712), np.uint32)
        w[0, 0] = 1792 | 65536
        w[0, 23] = 1793 | 65536
        w[0, 178] = 60 << 8 | 16
        w[0, 192:384] = 0xffffffff
        e = np.zeros((1,4,576,4), np.uint32)
        if config.deep and graph and cuda and value:
            actor_widths = (min(4, batch), 8, root_width)
            if config.evals is None:
                actor_widths = (1, 4, 8, 16, root_width)
            root = GraphBuckets(actor, actor_widths)
            value = GraphBuckets(value.model, (4, 8, 16, leaf_width), value=True)
            root.warm(w, e)
            value.warm(w)
        act, tile = root(w, e)
        policy.choose(w[0], e[0], act[0], tile[0], np.zeros(6, bool),
                      np.zeros((4, 576), bool), 0, self.settings)
        if value:
            value(np.repeat(w, self.chunk, axis=0))
        self.network = NetworkQueue(root, value, width=root_width if config.deep else batch,
                                    value_width=leaf_width,
                                    wait_ms=(.4 if config.deep else 1.5) if batch > 1 else 0.)
        try:
            self._calibrate(w, e, cuda)
        except BaseException:
            self.network.close()
            raise

    def _calibrate(self, w, e, cuda):
        self.leaf_ms = 0.
        self.calibration = None
        if self.config.evals is None:
            from .adaptive_search import calibrate
            self.calibration = calibrate(self.network, w, e, self.chunk, self.sim_workers)
            self.leaf_ms = self.calibration.value[self.chunk]
            return
        self.network.request(w, e, 60.)
        if self.tables:
            # Calibrate on the inference thread, whose CPU affinity and thread
            # settings can be different from the thread loading the model.
            while True:
                sample = np.repeat(w, self.chunk, axis=0)
                self.network.request(sample, None, 60.)
                estimates = []
                for _ in range(3):
                    start = time.monotonic()
                    self.network.request(sample, None, 60.)
                    estimates.append(1000 * (time.monotonic() - start))
                self.leaf_ms = float(np.median(estimates))
                if cuda or self.chunk <= 2 or self.leaf_ms < self.config.time_ms * .62:
                    break
                self.chunk = max(2, self.chunk // 2)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.network.close()

    def new_seat(self, *, side, seed):
        seat = SearchSeat(self)
        seat.reset(side=side, seed=seed)
        return seat


class PublicBot:
    """Adapt a one-based decide() result to the external Wave-3 API."""

    def act(self, words, effects, tick, names, legal, tiles):
        if int(words[177]) != tick:
            raise ValueError("Tick mismatch")
        slot, pos = self.decide(words, effects)
        if not slot:
            return None
        if not legal[slot-1] or (slot <= 4 and not tiles[slot-1, pos]) or (slot > 4 and pos):
            raise ValueError("Action does not match the external mask")
        return slot-1, pos


class SearchSeat(PublicBot):
    def __init__(self, engine):
        self.engine = engine
        self.tree = PublicTree(engine.tables, engine.sim_workers) if engine.tables else None
        self.rng = torch.Generator(device="cpu")
        self.last_tick = None
        self.state = None
        self.closed = False
        self._progress = None
        self.pace = None
        if getattr(engine, "calibration", None) is not None:
            self.pace = engine.calibration.copy()

    def reset(self, *, side, seed, deck=None):
        if self.closed:
            raise RuntimeError("This seat was closed")
        side = {"blue": 0, "red": 1}.get(side, side)
        self.state = init_seat_rng(seed, side)
        self.last_tick = None
        self.last_evals = 0
        self.last_depth = self.last_fast = 0
        self.last_roots = self.last_waves = self.last_policy = 0
        self.stop_reason = ""
        self.reason = "reset"
        self.round_ms = self.engine.leaf_ms
        if self.tree:
            self.tree.reset(side)

    def close(self):
        self.closed = True
        self.state = None
        if self.tree:
            self.tree.close()

    def _filter(self, plan, w, e, count):
        """Keep early policy proposals and allocate the rest by estimated Q."""
        q = self.engine.action_value(w, e, plan.actions, plan.priors)
        self.last_fast = self.last_evals = len(q)
        # Always retain the sampled release action and high-probability
        # alternatives. Never let Q overrule the final full-network score.
        locked = min(count // 2, len(q))
        rank = np.argsort(-(q + plan.priors)[locked:], kind="stable")
        idx = np.r_[np.arange(locked), locked + rank[:count-locked]]
        return Plan(plan.actions[idx], plan.priors[idx], plan.fallback)

    def _compact_finish(self, plan, cfg, stop, ids, estimate, enemy, best, breadth):
        """Advance both retained branches twice and jointly evaluate the leaves.

        The second and third horizon have identical root IDs. No fresh
        decision depends on a value from the second horizon, so their value
        requests fit in a single batch. Terminal branches end the rollout.
        """
        now = time.monotonic
        if len(ids) != 2 or stop-now() < .008:
            return best
        w, code, effects = self.tree.beam(ids, enemy=enemy, max_us=max(1, int((stop-now())*5e5)))
        if len(code) != 2 or code.any():
            return best
        packs, status = [], []
        for j in range(2):
            if stop-now() < .005:
                break
            actions, count = self.engine.reply_ranker(w, effects, cfg.reply_ticks, breadth)
            self.last_fast += count
            self.last_evals += count
            w, code, effects = self.tree.beam(ids, actions, enemy=enemy and j == 0, with_policy=j == 0,
                                              max_us=max(1, int((stop-now())*6e5)))
            if len(code) != 2 or np.any(code < 0):
                break
            packs.append(w)
            status.append(code)
            if code.any():
                break
        if not packs:
            return best
        scores = self.engine.network.request(np.concatenate(packs), None, stop-now())
        if scores is None:
            self.reason = "deep_value_timeout"
            return best
        self.last_evals += len(scores)
        for j, v in enumerate(scores.reshape(-1, 2)):
            alpha = cfg.reply_weight if j == 0 and enemy else cfg.continuation_weight
            after = np.arctanh(np.clip(.97*v, -.97, .97))
            estimate = estimate + alpha * (after - estimate)
        self.last_depth = 1 + len(packs)
        self.reason = "deep" if len(packs) == 2 else "reply" if enemy else "followup"
        smaller = Plan(plan.actions[ids], plan.priors[ids], best)
        return smaller.select(np.tanh(estimate)/.97, status[-1])

    def _deep_search(self, plan, cfg, stop, *, breadth=0):
        """Keep an executable best root move after every complete level."""
        eng = self.engine
        width = 2 if breadth else cfg.evals // 8
        ids = np.arange(len(plan.actions), dtype=np.int32)
        actions = plan.actions
        best = plan.fallback
        estimate = None
        cached = None
        opponent_known = self.tree.all_revealed
        for level in range(3):
            enemy = level == 1 and opponent_known
            if level:
                if width < 2 or len(ids) < 2 or stop - time.monotonic() < .008:
                    break
                # Before all eight enemy cards are seen, project only our
                # own deployments. Use no hypothetical opponent identities.
                if cached is None:
                    w, status, oracle = self.tree.beam(
                        ids, enemy=enemy, max_us=max(1, int((stop-time.monotonic())*6e5)))
                    if len(w) != len(ids) or status.any():
                        break
                else:
                    w, oracle = cached
                logits = eng.network.request(w, oracle, stop-time.monotonic())
                if logits is None:
                    self.reason = "deep_policy_timeout"
                    break
                self.last_evals += len(ids)
                actions = _responses(w, *logits, cfg)
            left = stop - time.monotonic()
            if left < .003:
                break
            # All surviving branches will next be inspected by our policy.
            # Produce its EffectOracle now and share the same ghost rollout.
            w, codes, effects = self.tree.beam(ids, actions, start=not level, enemy=enemy,
                                               with_policy=level == 1, max_us=max(1, int(left*7e5)))
            if len(w) < 2 or (level and len(w) != len(ids)):
                break
            parts = []
            for first in range(0, len(w), eng.chunk):
                result = eng.network.request(w[first:first+eng.chunk], None, stop-time.monotonic())
                if result is None:
                    self.reason = "deep_value_timeout"
                    break
                self.last_evals += len(result)
                parts.append(result)
            if not parts:
                break
            values = np.concatenate(parts)
            if level and len(values) != len(ids):
                break
            ids, codes = ids[:len(values)], codes[:len(values)]
            after = np.arctanh(np.clip(.97 * values, -.97, .97))
            if level:
                alpha = cfg.reply_weight if enemy else cfg.continuation_weight
                estimate = estimate + alpha * (after - estimate)
            else:
                estimate = after
            score = estimate + plan.priors[ids]
            score[codes == 1] = 10. + .01 * plan.priors[ids[codes == 1]]
            score[codes == 2] = -10.
            score[codes == 3] = 0.
            score[(codes < 0) | ~np.isfinite(score)] = -np.inf
            order = np.argsort(-score, kind="stable")
            top = order[0]
            if not np.isfinite(score[top]):
                break
            best = tuple(map(int, plan.actions[ids[top], :2]))
            self.last_depth = level + 1
            self.reason = ("beam", "reply" if enemy else "followup", "deep")[level]
            if codes[top] or len(values) != len(actions) or level == 2:
                break
            keep = order[:width]
            if np.any(codes[keep]) or not np.isfinite(score[keep]).all():
                break
            ids, estimate = ids[keep], estimate[keep]
            if breadth:
                return self._compact_finish(plan, cfg, stop, ids, estimate, opponent_known, best, breadth)
            if effects is not None:
                cached = w[keep], effects[keep]
        return best

    def _search(self, plan, stop):
        eng = self.engine
        results, codes = [], []
        for start in range(0, len(plan.actions), eng.chunk):
            budget = (stop - time.monotonic()) * 1000
            reserve = max(4., self.round_ms * 1.15)
            if not start and budget > 10.:
                # A transient warm-up spike should not disable search forever.
                reserve = min(reserve, budget * .85)
            if budget < reserve + 2.:
                self.reason = "budget"
                break
            actions = plan.actions[start:start+eng.chunk]
            w, status = self.tree.expand(actions, max_us=max(1, int(1000 * (budget-reserve))))
            if not len(w):
                self.reason = "budget"
                break
            t = time.monotonic()
            v = eng.network.request(w, None, stop-t)
            if v is None:
                self.reason = "value_timeout"
                self.round_ms = max(self.round_ms, budget)
                break
            self.round_ms = .8 * self.round_ms + .2 * (time.monotonic()-t)*1000
            results.append(v)
            codes.append(status)
            self.last_evals += len(v)
            if len(w) < len(actions):
                self.reason = "budget"
                break
        if not results:
            return plan.fallback
        first, statuses = np.concatenate(results), np.concatenate(codes)
        best = plan.select(first, statuses)
        idx = plan.shortlist(first, statuses)
        if idx is None:
            return best
        # Charge both policy predictions and post-reply values to the same
        # budget. A partial second round never displaces the first round.
        cfg = eng.config
        budget = stop - time.monotonic()
        if budget < max(.008, self.round_ms * .0017):
            return best
        actions = plan.actions[idx]
        view, code, oracle = self.tree.expand(actions, forecast=True, max_us=int(budget*5e5),
                                              self_followup=plan.self_followup)
        if len(code) != len(idx) or code.any():
            return best
        logits = eng.network.request(view, oracle, stop-time.monotonic())
        if logits is None:
            self.reason = "reply_timeout"
            return best
        self.last_evals += len(idx)
        response = _responses(view, *logits, cfg)
        budget = stop - time.monotonic()
        if budget < .004:
            return best
        later, final = self.tree.expand(actions, responses=response, max_us=int(budget*7e5),
                                        self_followup=plan.self_followup)
        if len(final) != len(idx):
            return best
        second = eng.network.request(later, None, stop-time.monotonic())
        if second is None:
            self.reason = "reply_timeout"
            return best
        self.last_evals += len(idx)
        self.reason = "followup" if plan.self_followup else "reply"
        return plan.combine(idx, first, second, final, cfg)

    def decide(self, words, effects, *, evals=None, time_ms=None, started_ns=None):
        """Return one-based option and tile, or (0,0) to wait. Call once per tick.

        Optional limits can lower the engine's configured budget for this
        decision. Even a zero-budget turn keeps the public history up to date.
        """
        start = time.monotonic()
        if started_ns is not None:
            if type(started_ns) is not int or not 0 <= started_ns <= time.monotonic_ns():
                raise ValueError("Use time.monotonic_ns() from the start of this turn")
            start = started_ns / 1.e9
        cfg = self.engine.config
        if evals is not None or time_ms is not None:
            cfg = cfg.limited(evals, time_ms)
        stop = start + .001 * (min(225., .95 * cfg.time_ms) if cfg.evals is None
                               else min(235., .97 * cfg.time_ms))
        legal, cells = policy._public(words, effects)
        tick = int(words[177])
        if self.state is None or (self.last_tick is not None and tick <= self.last_tick):
            raise ValueError("Call reset before a game, and decide once per tick in order")
        self.last_tick = tick
        self.last_evals = 0
        self.last_depth = self.last_fast = 0
        self.last_roots = self.last_waves = self.last_policy = 0
        self.stop_reason = ""
        self.reason = "gate"
        ready = self.tree is not None and self.tree.observe(np.ascontiguousarray(words))
        if not legal.any():
            self.reason = "forced"
            self.state = policy._split(self.state)[0]
            return 0, 0
        # Own copies keep timed-out, still-running kernels independent of future steps.
        submitted = time.monotonic()
        if submitted >= stop:
            self.reason = "actor_timeout"
            self.state = policy._split(self.state)[0]
            return 0, 0
        output = self.engine.network.request(words[None].copy(), effects[None].copy(), stop-time.monotonic())
        if output is None:
            self.reason = "actor_timeout"
            self.state = policy._split(self.state)[0]
            return 0, 0
        a, t = output[0][0], output[1][0]
        if cfg.evals is None:
            self.pace.observe_root(1000.*(time.monotonic()-submitted))
        gate = self.engine.settings
        lock = getattr(self.engine, "_sample_lock", None)
        if lock is None:
            slot, tile, self.state = policy.choose(words, effects, a, t, legal, cells,
                                                   self.state, gate, self.rng)
        elif lock.acquire(timeout=max(0., stop-time.monotonic())):
            # Avoid a burst of short PyTorch operations from all seats at once.
            try:
                slot, tile, self.state = policy.choose(words, effects, a, t, legal, cells,
                                                       self.state, gate, self.rng)
            finally:
                lock.release()
        else:
            self.reason = "sampler_timeout"
            self.state = policy._split(self.state)[0]
            return 0, 0
        move = (slot, tile)
        if ready and cfg.evals is None:
            if slot and time.monotonic() < stop:
                from .adaptive_search import search
                stream = placements(words, effects, a, t, legal, cells, move, cfg, gate.finish)
                move = search(self, cfg, stream, move, stop)
        elif ready and time.monotonic() < stop:
            deep = cfg.deep and cfg.evals >= 16
            filtered = deep and cfg.q_filter and cfg.evals >= 32
            breadth = 0
            if filtered and cfg.compact_replies and cfg.evals >= 64:
                # 64: 34 root Q + 6 root V + 2 branches x 2 layers x (5 reply Q + 1 V).
                # 128: 80 root Q + 8 root V + 2 branches x 2 layers x (9 reply Q + 1 V).
                roots, breadth = (8, 9) if cfg.evals >= 96 else (6, 5)
                root_cfg = replace(cfg, replies=0, evals=cfg.evals-roots-4*(1+breadth))
            elif filtered:
                full = 24 if cfg.evals >= 96 else 16
                root_cfg = replace(cfg, replies=0, evals=cfg.evals-full)
            elif deep:
                root_cfg = replace(cfg, replies=0, evals=cfg.evals-4*(cfg.evals//8))
            else:
                root_cfg = cfg
            plan = propose(words, effects, a, t, legal, cells, move, root_cfg, gate.finish,
                           revealed=cfg.replies and self.tree.all_revealed)
            if plan:
                self.reason = "search"
                if breadth:
                    plan = self._filter(plan, words, effects, roots)
                elif filtered:
                    plan = self._filter(plan, words, effects, full//2)
                    cfg = replace(cfg, evals=full)
                move = self._deep_search(plan, cfg, stop, breadth=breadth) if deep else self._search(plan, stop)
        elif self.tree and not ready:
            self.reason = "desync"
        if self.tree:
            self.tree.commit(*move)
        return move
