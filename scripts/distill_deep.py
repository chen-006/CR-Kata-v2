"""Recreate the two compact search models from public gate_sharp duel traces.

Use a separate output directory and the non-test teacher traces packaged
with the experiment. The simulation referee replays recorded commands.
The models see public observations, action candidates, and teacher targets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.action_value import features
from runtime.crsim_v4_min import CrSimV4Engine, CrSimV4Battle, Deck, I
from scripts.kata_duel import schedule


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def standard(d):
    return Deck((I*8)(*d.card_ids), (I*8)(), 0, 11, 11, 0)


def replay(path, engine):
    cfg = json.loads((path/"run.json").read_text())["config"]
    if cfg["split"] not in ("dev", "select") or cfg.get("timed") or not cfg["trace"]:
        raise ValueError("Expected a traced development or selection teacher run")
    games = schedule(cfg["split"], cfg["seed"], cfg["pairs"], cfg.get("offset", 0), cfg.get("mutate", False))
    turns = {}
    for action in read(path/"plays.jsonl"):
        g, side, tick = action[:3]
        turns.setdefault(g, {}).setdefault(tick, []).append(action)
    labels = {}
    for g, t, a, pr, v, code, chosen in read(path/"search.jsonl"):
        if len(a) >= 2 and not any(code) and all(move[0] for move in a):
            labels.setdefault(g, {})[t] = (a, pr, v)
    # Preserve the minibatch order of the initial segmented replay.
    chunks, chunk = {}, []
    for game, (_, side, seed, left, right) in enumerate(games):
        moves = turns.get(game, {})
        teacher = labels.get(game, {})
        with CrSimV4Battle(engine) as battle:
            battle.init_paired_deck(seed, standard(left), standard(right))
            last = 0
            for tick in sorted(set(moves) | set(teacher)):
                battle.step(tick-last)
                last = tick
                actions = sorted(moves.get(tick, []), key=lambda a: a[1])
                if tick in teacher:
                    w, e, fault = battle.extract_obs_v4_public(side)
                    if fault or w[177] != tick:
                        raise ValueError("Observer drift")
                    play = next((r for r in actions if r[1] == side), None)
                    if play and (w[179:185].tolist() != play[4] or (w[1:6]&65535).tolist() != play[5]
                                 or play[6] <= 4 and e[play[6]-1, play[7]].view(np.int8).tolist() != play[-1]):
                        raise ValueError("Teacher observation differs from replay")
                    chunk.append((w, e, *teacher[tick], cfg["split"] == "select"))
                for action in actions:
                    if not battle.submit_action(action[1], *action[6:8])[0]:
                        raise ValueError("Rejected teacher action")
        if len(chunk) >= 300 or game == 2*cfg["pairs"] - 1:
            chunks[f"{path.name}_{game}.pkl"] = chunk
            chunk = []
    return chunks


def arrays(params):
    return {f"p{i}": x.detach().numpy() for i, x in enumerate(params)}


def weights(model, scale):
    for layer in model:
        if isinstance(layer, nn.Linear):
            factor = scale if layer.out_features == 1 else 1.
            yield layer.weight.T.contiguous() * factor
            yield layer.bias * factor


def center(t, group, sizes):
    return t - (t.new_zeros(len(sizes)).index_add_(0, group, t)/sizes)[group]


def train_q(rows, dest):
    torch.set_num_threads(2)
    torch.manual_seed(184257)
    x = torch.from_numpy(np.concatenate([features(w, e, a, p) for w, e, a, p, _, _ in rows]))
    y = torch.from_numpy(np.concatenate([np.arctanh(np.clip(.97*np.array(v, np.float32), -.97, .97))
                                         for _, _, _, _, v, _ in rows]))
    n = torch.tensor([len(row[2]) for row in rows])
    val = torch.tensor([row[-1] for row in rows])
    g = torch.arange(len(n)).repeat_interleave(n)
    y = center(y, g, n).clip(-.6, .6)*10
    mu, scale = x[~val[g]].mean(0), 1/x[~val[g]].std(0).clamp_min(.085)
    x = ((x-mu)*scale).clip(-6, 6)
    model = nn.Sequential(nn.Linear(x.shape[1], 80), nn.ReLU(), nn.Linear(80, 40), nn.ReLU(), nn.Linear(40, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.035)
    offsets, cols = n.cumsum(0)-n, torch.arange(n.max())
    train = torch.where(~val)[0]
    print("Q positions", len(train), int(val.sum()), "actions", len(x), flush=True)
    best = float("inf")
    for epoch in range(39):
        if epoch in (16, 28):
            opt.param_groups[0]["lr"] *= .4
        model.train()
        for part in train[torch.randperm(len(train))].split(160):
            ids = (offsets[part, None]+cols)[cols[None, :] < n[part, None]]
            groups = torch.arange(len(part)).repeat_interleave(n[part])
            pred = center(model(x[ids]).flatten(), groups, n[part])
            loss = F.smooth_l1_loss(pred, y[ids], beta=.6) + .2*F.mse_loss(pred, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prediction = center(model(x).flatten(), g, n)
            p, t = prediction[val[g]], y[val[g]]
            idx = (offsets[val, None]+cols).clamp_max(len(y)-1)
            mask = cols[None, :] < n[val, None]
            q = prediction[idx].masked_fill(~mask, -1.e4)
            z = y[idx].masked_fill(~mask, -1.e4).gather(1, q.argsort(1, descending=True))
            error = p-t
            metric = (float(error.std()) + .12*float(error.abs().mean())
                      - .025*float(z[:, 0].mean()) - .025*float(z[:, :4].max(1).values.mean()))
            if metric < best:
                best = metric
                factor = float((p*t).sum()/(p*p).sum())
                np.savez(dest/"action_value.npz", **arrays([mu, scale, *weights(model, factor)]))
                print("Q selected", epoch, metric, flush=True)


def train_reply(rows, dest):
    torch.manual_seed(451811)
    torch.set_num_threads(1)
    rng = np.random.default_rng(211617)
    heat = np.zeros((256, 576), np.float32)
    for w, _, actions, _, _, val in rows:
        if val:
            continue
        for i, (k, z, _) in enumerate(actions[:4]):
            if 1 <= k <= 4:
                for tile in (z, z//18*18+17-z%18):
                    heat[int(w[k])&255, tile] += 1/(i+1)
    h = torch.from_numpy(heat.reshape(-1, 1, 32, 18))
    smooth = F.avg_pool2d(h, 3, stride=1, padding=1)
    h = h*.5+smooth*2+.15*smooth.mean(0, keepdim=True)+.01
    heat = (h.log()-h.amax((2, 3), keepdim=True).log()).reshape(-1, 576).numpy()
    data, card, flags = [], [], []
    for w, e, actions, _, _, val in rows:
        if not 1 <= actions[0][0] <= 4:
            continue
        pool = np.flatnonzero(np.unpackbits(w[104:176].view(np.uint8), bitorder="little"))
        if len(pool) < 20:
            continue
        ix = rng.choice(pool, 15, replace=False)
        options = np.vstack([actions[0][:2], np.column_stack((ix//576+1, ix%576))])
        ids = w[options[:, 0]].astype(np.int32)&255
        data.append(features(w, e, options, heat[ids, options[:, 1]]*.03))
        card.append(ids)
        flags.append(val)
    x, c, val = torch.tensor(np.array(data)), torch.tensor(np.array(card)).long(), torch.tensor(flags)
    train = (~val).nonzero().flatten()
    mu, scale = x[~val].mean((0, 1)), 1/x[~val].std((0, 1)).clamp_min(.09)
    x = ((x-mu)*scale).clip(-6, 6)
    d = nn.Embedding(256, 12)
    m = nn.Sequential(nn.Linear(x.shape[-1]+12, 64), nn.ReLU(), nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(list(d.parameters())+list(m.parameters()), lr=.004, weight_decay=.025)

    def predict(idx):
        return m(torch.cat([x[idx], d(c[idx])], -1)).squeeze(-1)

    best = float("inf")
    for epoch in range(19):
        for ids in train[torch.randperm(len(train))].split(128):
            loss = -predict(ids).log_softmax(1)[:, 0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = predict(val)
            loss = float(-scores.log_softmax(1)[:, 0].mean())
            if loss < best:
                best = loss
                params = [mu, scale, d.weight]
                for layer in m:
                    if isinstance(layer, nn.Linear):
                        params.extend((layer.weight.T.contiguous(), layer.bias))
                np.savez_compressed(dest/"reply.npz", heat=heat.astype("f2"), **arrays(params))
                print("Reply selected", epoch, loss, float((scores.argmax(1)==0).float().mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("traces", nargs="+", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    segments = {}
    with CrSimV4Engine() as engine:
        for path in args.traces:
            chunks = replay(path, engine)
            if segments.keys() & chunks.keys():
                raise ValueError("Use distinct trace directory names")
            segments.update(chunks)
    samples = [row for key in sorted(segments) for row in segments[key]]
    train_q(samples, args.out)
    train_reply(samples, args.out)
    for path in sorted(args.out.glob("*.npz")):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
