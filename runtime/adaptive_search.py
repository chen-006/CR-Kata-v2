"""Deadline-driven Apex search with progressive widening and public continuations.

A wave owns the C++ beam until it is exhausted. Later waves consume the next
unique placements in policy order. A shallow partial wave cannot replace a
move already compared at a deeper horizon. The only row limits are per batch.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from time import monotonic

import numpy as np

from .kata_search import _responses


def _bucket(curve, n):
    return next((k for k in curve if k >= n), max(curve))


@dataclass
class Pace:
    """Time in ms for complete inference requests and public simulation rows.

    The startup curves are measured on the serving thread. A seat owns its
    live copy, so two simultaneous matches never exchange plans or states.
    """
    actor: dict
    value: dict
    advance: float
    inspect: float
    delay: float = 0.

    def copy(self):
        return Pace(self.actor.copy(), self.value.copy(), self.advance, self.inspect, self.delay)

    def observe_root(self, ms):
        # Queueing on a shared accelerator changes faster than game positions.
        # Forget past contention as soon as the machine becomes available.
        extra = min(80., max(0., ms-self.actor[1]))
        self.delay += (.34 if extra > self.delay else .18)*(extra-self.delay)

    def observe_model(self, policy, n, ms):
        curve = self.actor if policy else self.value
        k = _bucket(curve, n)
        before = curve[k]
        cost = min(3.*before, max(.4*before, ms-self.delay))
        curve[k] += .23*(cost-before)

    def observe_sim(self, inspect, n, ms):
        if n > 0:
            key = "inspect" if inspect else "advance"
            old = getattr(self, key)
            # A rare preemption must not suppress search for a whole match.
            actual = max(.01, min(4.*old, ms/n))
            setattr(self, key, .70*old + .30*actual)

    def model(self, policy, n):
        curve = self.actor if policy else self.value
        full, tail = divmod(n, max(curve))
        return full*(curve[max(curve)]+self.delay) + (
            curve[_bucket(curve, tail)]+self.delay if tail else 0.)

    def root_cost(self, n):
        return self.model(False, n) + n*self.advance

    def reply_cost(self, n, *, inspect=True):
        return self.root_cost(n) + self.model(True, n) + (n*self.inspect if inspect else 0.) + .32

    def wave_width(self, ms, required=0):
        """Select a batch that can afford useful follow-ups before widening."""
        max_value = max(self.value)
        max_actor = max(self.actor)
        choices = (64, 48, 32, 24, 16, 12, 8, 6, 4, 2)
        for depth in ((required,) if required else (3, 2, 1)):
            for n in choices:
                if n > 2*max_value or (depth > 1 and n < 8):
                    continue
                children = min(max_actor, max(2, n//4))
                estimate = self.root_cost(n) + (depth-1)*self.reply_cost(children)
                if estimate*1.08 <= ms:
                    return n
        # Never give up on a small first comparison because of one warm-up
        # spike. A late request cannot replace the sampled root action.
        if not required and ms > max(2., self.root_cost(2)*.63):
            return 2
        return 0

    def reply_width(self, ms, available, rounds, cached):
        limit = min(max(self.actor), available)
        for steps in range(rounds, 0, -1):
            for n in (16, 8, 4, 2):
                if n > limit:
                    continue
                price = self.reply_cost(n, inspect=not cached)
                price += (steps-1)*self.reply_cost(n)
                if price*1.08 <= ms:
                    return n
        return 0


def calibrate(network, words, effects, chunk, workers):
    """Warm the worker and time its actual graph buckets before starting play."""
    def curve(policy, widths):
        times = {}
        for n in widths:
            w = np.repeat(words, n, axis=0)
            e = np.repeat(effects, n, axis=0) if policy else None
            values = []
            for i in range(4):
                t = monotonic()
                if network.request(w, e, 60.) is None:
                    raise TimeoutError("Search calibration failed")
                if i:
                    values.append((monotonic()-t)*1000.)
            times[n] = max(.01, float(np.median(values)))
        return times

    actor = curve(True, [n for n in (1, 2, 4, 8, 16) if n <= chunk])
    # CPU eager execution has a useful intermediate size at six. CUDA
    # already pads six rows to its pre-warmed eight-row graph.
    sizes = (2, 4, 6, 8) if chunk == 8 else (2, 4, 8, 16, 32)
    value = curve(False, [n for n in sizes if n <= chunk])
    return Pace(actor, value, .80/workers, .55/workers)


class _Turn:
    def __init__(self, seat, cfg, fallback, deadline):
        self.seat, self.cfg = seat, cfg
        self.pace = seat.pace
        self.stop = deadline
        self.best = fallback
        self.score = -np.inf
        self.revealed = seat.tree.all_revealed
        self.won = False
        # Beyond the third level a hidden opponent deck would make another
        # projection of only our own cards especially unreliable.
        self.max_depth = 5 if self.revealed else 3

    def left(self):
        return 1000.*(self.stop-monotonic()) - 1.

    def checkpoint(self):
        if self.seat._progress is not None:
            self.seat._progress(self.best)

    def evaluate(self, w, e=None):
        start = monotonic()
        left = self.stop-start
        if left <= .001:
            self.seat.stop_reason = "deadline"
            return None
        result = self.seat.engine.network.request(w, e, left)
        if result is None:
            self.seat.stop_reason = "policy_timeout" if e is not None else "value_timeout"
            return None
        self.pace.observe_model(e is not None, len(w), (monotonic()-start)*1000.)
        self.seat.last_evals += len(w)
        if e is not None:
            self.seat.last_policy += len(w)
        return result

    def simulate(self, ids, actions, *, first=False, enemy=False, with_policy=False):
        inspect = actions is None
        reserve = self.pace.model(inspect, min(len(ids), self.seat.engine.chunk))
        left = self.left()
        if left <= 1.:
            self.seat.stop_reason = "deadline"
            return None
        # Even if the forecast is high, leave a small slice for a first
        # simulation. The independent network timeout is still authoritative.
        budget = max(.1, left-min(.82*left, reserve))
        t = monotonic()
        w, codes, fx = self.seat.tree.beam(
            ids, actions, start=first, enemy=enemy, with_policy=with_policy,
            max_us=max(1, int(budget*1000.)))
        self.pace.observe_sim(inspect, len(w), (monotonic()-t)*1000.)
        if len(w) < 2 or (not first and len(w) != len(ids)):
            self.seat.stop_reason = "partial_sim"
            return None
        return w, codes, fx

    def compare(self, actions, priors, ids, utility, codes, depth):
        """Publish only a completed comparison. Terminal wins take priority."""
        scores = utility + priors[ids]
        wins = codes == 1
        scores[wins] = 10. + .01*priors[ids[wins]]
        scores[codes == 2] = -10.
        scores[codes == 3] = 0.
        scores[(codes < 0) | ~np.isfinite(scores)] = -np.inf
        order = np.argsort(-scores, kind='stable')
        k = order[0]
        if not np.isfinite(scores[k]):
            return None
        self.won = bool(wins[k])
        if (self.won or depth > self.seat.last_depth or
                (depth == self.seat.last_depth and scores[k] > self.score)):
            self.score = float(scores[k])
            self.best = tuple(map(int, actions[ids[k], :2]))
            self.seat.last_depth = depth
            self.seat.reason = ("beam", "reply" if self.revealed else "followup",
                                "deep", "deep4", "deep5")[depth-1]
            self.checkpoint()
        if codes[k] or depth == self.max_depth:
            return None
        valid = order[(codes[order] == 0) & np.isfinite(scores[order])]
        return valid if len(valid) >= 2 else None

    def wave(self, pairs):
        """Advance one bounded working set. A move survives every interruption."""
        seat, cfg, chunk = self.seat, self.cfg, self.seat.engine.chunk
        actions, priors = zip(*pairs)
        actions = np.array(actions, np.int32)
        priors = np.array(priors, np.float32)
        ids = np.arange(len(actions), dtype=np.int32)
        first = self.simulate(ids, actions, first=True)
        if first is None:
            return
        w, codes, _ = first
        # Avoid staking the entire CPU turn on a single long batch. Once
        # the first comparison is ready, a late tail cannot erase it.
        if (chunk == 8 and len(w) > 4 and not seat.last_depth and
                self.pace.model(False, min(len(w), chunk)) > .78*self.left()):
            chunk = 6 if len(w) >= 8 else 4
        values = []
        for i in range(0, len(w), chunk):
            if (i and seat.engine.chunk == 8 and
                    self.pace.model(False, min(len(w)-i, chunk)) > self.left()*1.10):
                seat.stop_reason = "time"
                return
            v = self.evaluate(w[i:i+chunk])
            if v is None:
                return
            seat.last_roots += len(v)
            values.append(v)
            end = i+len(v)
            estimate = np.arctanh(np.clip(.97*np.concatenate(values), -.97, .97))
            order = self.compare(actions, priors, ids[:end], estimate, codes[:end], 1)
            if self.won:
                return
        if order is None or len(w) != len(actions):
            return
        # Spend the rest on the most promising lines. Width is reconsidered
        # after each network and simulator batch, including queue delays.
        available = min(len(order), max(2, len(w)//4))
        cache = None
        for depth in range(2, self.max_depth+1):
            enemy = self.revealed and depth%2 == 0
            target = 3 if depth <= 3 else self.max_depth
            count = self.pace.reply_width(self.left(), available, target-depth+1,
                                          cached=cache is not None)
            if not count:
                return
            keep = order[:count]
            ids = ids[keep]
            estimate = estimate[keep]
            if cache is None:
                ready = self.simulate(ids, None, enemy=enemy)
                if ready is None:
                    return
                view, status, effect = ready
                if status.any():
                    return
            else:
                view, effect = cache[0][keep], cache[1][keep]
            logits = self.evaluate(view, effect)
            if logits is None:
                return
            replies = _responses(view, *logits, cfg)
            # Full public observation for a subsequent own reply can be
            # exported during the same simulation that provides the value.
            save = depth < self.max_depth and (not self.revealed or enemy)
            advanced = self.simulate(ids, replies, enemy=enemy, with_policy=save)
            if advanced is None:
                return
            w, codes, fx = advanced
            v = self.evaluate(w)
            if v is None or np.any(codes < 0):
                return
            weight = cfg.reply_weight if enemy else cfg.continuation_weight
            if depth > 3:
                weight *= .5
            after = np.arctanh(np.clip(.97*v, -.97, .97))
            estimate += weight*(after-estimate)
            order = self.compare(actions, priors, ids, estimate, codes, depth)
            if order is None:
                return
            available = len(order)
            cache = (w, fx) if save else None


def search(seat, cfg, stream, fallback, deadline):
    turn = _Turn(seat, cfg, fallback, deadline)
    # Return a usable decision to a guarded host before starting expensive
    # work. The action submitted on the public tree is confirmed by the host.
    turn.checkpoint()
    while True:
        count = turn.pace.wave_width(turn.left(), seat.last_depth)
        if count == 0:
            seat.stop_reason = "time"
            break
        pairs = list(islice(stream, count))
        if len(pairs) < 2:
            seat.stop_reason = "exhausted"
            break
        if seat.last_waves == 0:
            seat.reason = "search"
        seat.last_waves += 1
        turn.wave(pairs)
        if turn.won:
            seat.stop_reason = "win"
            break
        if seat.stop_reason:
            break
        if len(pairs) < count:
            seat.stop_reason = "exhausted"
            break
    return turn.best
