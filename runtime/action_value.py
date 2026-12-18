"""Small public action-value model for ordering a large set of legal moves.

Inputs are local geometry, public damage forecasts, hand features, the
published actor's log prior and candidate-specific V4 EffectOracle bytes.
Targets are relative values of counterfactual moves from the full public
simulator and Apex value head. No match ID, seed or opponent ID is an input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np


def features(w, effect, actions, prior):
    actions = np.asarray(actions, np.int32)
    n = len(actions)
    a, tile = actions[:, 0], actions[:, 1]
    k = (a - 1).clip(0, 3)
    cards = (a > 0) & (a <= 4)
    # Public features are packed two BF16 values per uint32.
    dyn = (w[384:3200].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(88, 64)
    x = (tile % 18).astype(np.float32) + .5
    y = (tile // 18).astype(np.float32) + .5
    effects = effect[k, tile].view(np.int8).astype(np.float32) / 32.
    effects[~cards] = 0.
    spell = ((int(w[176]) >> (12+k)) & 1) * cards
    side = (x >= 9).astype(np.int32)
    hp = w[179:185].astype(np.float32) / 3052
    base = np.column_stack((np.asarray(prior, np.float32) * 10, cards, a > 4, spell,
                            abs(x-9)/9, y/32, abs(y-16)/16, (y > 16),
                            hp[side], hp[1-side], hp[3+side], hp[4-side],
                            abs(x-9) < 2, y <= 5, y >= 26))
    hand = dyn[k+1][:, [0, 3, 5, 6, 8, 9, 18, 20]] * cards[:, None]
    shared = np.broadcast_to(dyn[0, [0, 1, 2, 5, 8, 11, 34, 35, 37, 38, 40, 60, 61, 62, 63]],
                             (n, 15))
    # Current and predicted distances. Absolute horizontal position and
    # lane-relative features preserve left/right symmetry.
    spatial = []
    ent = dyn[46:]
    live = ((w[46:88] >> 16) & 1).astype(bool)
    attrs = ent[:, [6, 13, 14, 23, 29, 35]]
    for offset in (198, 246):
        xy = w[offset:offset+42]
        xx = (xy & 65535).astype(np.float32)*.001
        yy = (xy >> 16).astype(np.float32)*.001
        d = (x[:, None]-xx)**2 + (y[:, None]-yy)**2
        weights = 1. / (1. + d * .12)
        for own in (0, 1):
            mask = (ent[:, 0] == own) & live & (xx <= 18) & (yy <= 32)
            z = weights * mask
            spatial.extend((z.max(1, keepdims=True), z.sum(1, keepdims=True), z @ attrs))
    return np.concatenate([base, hand, shared, effects, *spatial], axis=1).astype(np.float32)


class ActionValue:
    def __init__(self):
        path = Path(__file__).with_name("action_value.npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != "eb886c122c7d794110fd28c1da464106f9495cb0845c9739b7a6479e215ddd2b":
            raise ValueError("Unexpected action-value parameters")
        with np.load(path, allow_pickle=False) as f:
            self.params = [f[f"p{i}"] for i in range(8)]

    def __call__(self, words, effects, actions, priors):
        x = features(words, effects, actions, priors)
        mu, scale, w1, b1, w2, b2, w3, b3 = self.params
        x = np.clip((x - mu) * scale, -6, 6)
        x = np.maximum(0, x @ w1 + b1)
        x = np.maximum(0, x @ w2 + b2)
        return ((x @ w3 + b3).ravel() * .1).clip(-.4, .4)

class ReplyRanker:
    """Rank individual public reply candidates instead of a dense actor pass.

    Trained to recognize sampled gate_sharp moves among legal alternatives.
    A relative heat map supplies ordinary openings. The EffectOracle supplies
    opportunistic spell targets even on tiles rarely seen in the training set.
    """

    def __init__(self):
        path = Path(__file__).with_name("reply.npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != "93b34a9109bbc9a1b5936fa28ee49a0f6afe86efdefba10b4652ec391af08440":
            raise ValueError("Unexpected reply parameters")
        with np.load(path, allow_pickle=False) as f:
            self.heat = f["heat"].astype(np.float32)
            self.params = [f[f"p{i}"] for i in range(9)]

    def score(self, w, effect, count):
        legal = np.unpackbits(w[104:176].view(np.uint8), bitorder="little").reshape(4, 576)
        if not legal.any():
            return 0, 0, 0
        card = (w[1:5] & 255).astype(np.int32)
        heat = self.heat[card]
        moves = np.where(legal, heat, -np.inf)
        flags = int(w[176])
        for k in range(4):
            if (flags & (4096 << k)) and (flags & (1 << k)):
                fx = effect[k].view(np.int8)
                moves[k] += (.06 * fx[:, 0] + .05 * fx[:, 1] + .06 * fx[:, 2])
        # Reserve a candidate for each playable card. Then take alternatives
        # across the remaining legal cells, without replacement.
        best = moves.argmax(1)
        moves[np.arange(4), best] += 20.
        n = min(count, int(legal.sum()))
        chosen = np.argpartition(-moves.ravel(), n-1)[:n]
        slot, pos = np.divmod(chosen, 576)
        opts = np.column_stack((slot+1, pos))
        x = features(w, effect, opts, heat[slot, pos]*.03)
        mu, scale, embed, w1, b1, w2, b2, w3, b3 = self.params
        x = np.concatenate((np.clip((x-mu)*scale, -6, 6), embed[card[slot]]), axis=1)
        x = np.maximum(0, x @ w1 + b1)
        x = np.maximum(0, x @ w2 + b2)
        value = (x @ w3 + b3).ravel()
        j = int(value.argmax())
        # The classifier is conditional on a deployment. Preserve elixir
        # after our last play if no danger or imminent overflow is visible.
        if int(w[186]) < 82000:
            bits = w[384:3200].view(np.uint16).reshape(88, 64)
            enemy = (bits[46:, 0] == 0) & ((w[46:88] & 65536) != 0)
            if not enemy.any() and not bits[0, 28:31].any():
                return 0, 0, n
        return int(slot[j]+1), int(pos[j]), n

    def __call__(self, words, effects, ticks, count):
        rows = np.zeros((len(words), 3), np.int32)
        rows[:, 2] = ticks
        used = 0
        for j, (w, e) in enumerate(zip(words, effects)):
            slot, pos, n = self.score(w, e, count)
            rows[j, :2] = slot, pos
            used += n
        return rows, used
