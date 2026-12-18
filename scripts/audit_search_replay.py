"""Verify a --trace kata_duel run by replaying its actions without neural inference.

Only the independent referee receives both decks and all actions. Each diagnostic
replica receives its public observation and its own moves in chronological order.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.apex18m_decision import _feature
from runtime.apex18m_torch import sha256_file
from runtime.kata_search import SearchConfig
from runtime.public_tree import PublicTables, PublicTree
from scripts.kata_duel import paired_stats, result, schedule
from sim.crsim_vecenv_v2 import CrSimVecEnvV2
from train_cr.decks_v2 import STANDARD


def check(condition, *info):
    if not condition:
        raise ValueError(" ".join(map(str, info)))


def jsonlines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def units(w):
    """Order-independent visible type, allegiance, BF16 health fraction and coordinates."""
    return sorted((int(w[j]) & 65535, _feature(w, j, 0), _feature(w, j, 5), int(w[j + 152]))
                  for j in range(46, 88) if 257 <= (int(w[j]) & 65535) <= 1020)


def compare(counters, w, replica):
    counters["checked"] += 1
    counters["full_words"] += int(np.array_equal(w, replica))
    counters["units"] += int(units(w) == units(replica))
    for name, section in (("cards", slice(0, 6)), ("legal_moves", slice(104, 177)),
                          ("tower_hp_mana", slice(179, 187)), ("reveals", slice(24, 40))):
        counters[name] += int(np.array_equal(w[section], replica[section]))


def verify_timing(path, cfg, rows, actions, summary):
    budget = SearchConfig(**json.loads(cfg["search"])).evals if cfg["search"] else 0
    times, usage, reasons = [], Counter(), Counter()
    last = [-5] * len(rows)
    for game, side, tick, slot, tile, count, reason, ms, *extra in jsonlines(path / "timed.jsonl"):
        if budget is None:
            check(len(extra) == 5, "Missing adaptive telemetry")
            depth, roots, waves, policy, stop = extra
            check(0 <= depth <= 5 and 0 <= roots <= 4*576+3 and waves >= 0, "Invalid search counters")
            check(0 <= policy <= count-roots and isinstance(stop, str), "Invalid adaptive result")
            check(not depth or (waves and roots >= 2), "Missing root comparisons")
        elif extra:
            check(len(extra) <= 2 and extra[0] in range(4), "Invalid depth")
            if len(extra) == 2:
                check(0 <= extra[1] <= count, "Invalid compact evaluation count")
        key = game, side, tick
        check(0 <= game < len(rows) and side == rows[game]["seat"], "Wrong timed seat", key)
        check(tick == last[game] + 5, "Missing or unordered timed decision", key)
        last[game] = tick
        act = actions.get(key)
        check((slot, tile) == (act[3:5] if act else (0, 0)), "Timed action mismatch", key)
        check(count >= 0 and (budget is None or count <= budget)
              and math.isfinite(ms) and ms >= 0, "Invalid timing", key)
        usage[str(count)] += 1
        reasons[reason] += 1
        times.append(ms)
    for game, row in enumerate(rows):
        check(last[game] < row["ticks"] <= last[game]+5, "Truncated timing log", game)
    q = np.percentile(times, [50, 95, 99, 100]).round(3).tolist()
    report = dict(calls=len(times), reasons=dict(reasons), evaluations=dict(usage),
                  decision_ms=dict(zip(("median", "p95", "p99", "max"), q)),
                  overruns=sum(ms >= 250 for ms in times))
    check(report == summary["search"], "Timing summary mismatch")
    return report


def replay_batch(tables, games, rows, actions, first, n, workers, counters, gaps):
    with ExitStack() as stack:
        env = stack.enter_context(CrSimVecEnvV2(
            n, decision_ticks=5, num_threads=workers, auto_reset=False,
            include_privileged=False, enable_god_ghost=False, ghost_idle_mode=1, ghost_horizon=60))
        trees = [PublicTree(tables) for _ in range(2*n)]
        for k, tree in enumerate(trees):
            stack.callback(tree.close)
            tree.reset(k//n)
        for i in range(n):
            _, _, seed, left, right = games[first+i]
            env.set_env_decks(i, left.spec(STANDARD), right.spec(STANDARD))
            env.set_env_next_seed(i, seed)
        env.reset()
        packet = env.pack_v4()
        active = np.ones(n, bool)
        plays = np.zeros(2*n, np.int32)
        slots, tiles = np.zeros((2, 2*n), np.int32)
        for tick in range(0, 7200, 5):
            slots.fill(0)
            tiles.fill(0)
            for k, tree in enumerate(trees):
                if not active[k % n]:
                    continue
                game, side = first + k % n, k // n
                key = game, side, tick
                w = packet.packed[k]
                check(tick == int(w[177]), "Tick mismatch", key, w[177])
                move = actions.pop(key, None)
                if move:
                    mana, hp, hand, a, pos = move
                    check(mana == w[186] and hp == w[179:185].tolist() and
                          hand == (w[1:6] & 65535).tolist(), "Public state mismatch", key)
                    slots[k], tiles[k] = a, pos
                    plays[k] += 1
                    counters["plays"] += 1
                counters["observations"] += 1
                reveals = tree.stats[1]
                if tree.observe(w):
                    counters["synchronized"] += 1
                    if move or tick % 100 == 0 or tree.stats[1] != reveals:
                        compare(counters, w, tree.snapshot())
                    if move and not tree.commit(slots[k], tiles[k]):
                        counters["replica_refusals"] += 1
                else:
                    # Once synchronization is lost the seat keeps its root
                    # policy. Retain the first affected tick for each seat.
                    gap = gaps.setdefault((game, side), dict(
                        game=game, side=side, candidate=side == rows[game]["seat"],
                        tick=tick, end_tick=rows[game]["ticks"], observations=0, plays=0))
                    gap["observations"] += 1
                    gap["plays"] += int(bool(move))
            packet = env.step_v4(slots[:n], tiles[:n], slots[n:], tiles[n:], out=packet)
            check(packet.accepted[active].all() and not packet.fault[active].any(),
                  "Invalid replay step", first, tick)
            meta = packet.meta
            for i in np.flatnonzero(meta["done"] & active):
                game = first + i
                row = rows[game]
                # Early trace files counted the last five-tick step in full.
                end = int(meta["tick"][i])
                check(row["ticks"] in (end, tick+5), "Duration mismatch", game)
                check(row["plays"] == [plays[i], plays[i+n]], "Play count mismatch", game)
                check(row["hp"] == meta["curr_towers_hp"][i].tolist(), "Tower mismatch", game)
                check(row["result"] == int(meta["winner"][i])*(1-2*row["seat"]),
                      "Winner mismatch", game)
                active[i] = False
                counters["verified_games"] += 1
            if not active.any():
                return
        raise ValueError("Unfinished match")


def audit(path, limit=None, batch=8, workers=2):
    cfg = json.loads((path / "run.json").read_bytes())["config"]
    check(cfg["trace"], "Run kata_duel.py with --trace")
    games = list(schedule(cfg["split"], cfg["seed"], cfg["pairs"], cfg["offset"], cfg["mutate"]))
    rows = sorted(jsonlines(path / "games.jsonl"), key=lambda r: r["game"])
    check(len(rows) == len(games), "Missing games")
    for j, (row, (pair, side, seed, left, right)) in enumerate(zip(rows, games)):
        check((row["game"], row["pair"], row["seat"], row["seed"], row["left"], row["right"]) ==
              (j, pair, side, seed, left.deck_id, right.deck_id), "Schedule mismatch", j)
    summary = json.loads((path / "summary.json").read_bytes())
    scores = {**result(rows), **paired_stats(rows)}
    for key, value in scores.items():
        if key in summary:
            check(value == summary[key], "Summary mismatch", key)
    actions = {}
    for game, side, tick, mana, hp, hand, a, pos, *_ in jsonlines(path / "plays.jsonl"):
        key = game, side, tick
        check(key not in actions and 0 <= game < len(rows) and side in (0, 1),
              "Duplicate play or invalid game", key)
        check(1 <= a <= 6 and 0 <= pos < (576 if a <= 4 else 1), "Invalid action", key)
        actions[key] = mana, hp, hand, a, pos
    report = {"full_run": scores}
    if cfg.get("timed"):
        report["timing"] = verify_timing(path, cfg, rows, actions, summary)
    count = min(len(rows), limit) if limit is not None else len(rows)
    check(min(count, batch, workers) > 0, "Expected positive game and thread counts")
    tables = PublicTables()
    counters = Counter()
    gaps = {}
    for first in range(0, count, batch):
        replay_batch(tables, games, rows, actions, first, min(batch, count-first), workers, counters, gaps)
    check(all(k[0] >= count for k in actions), "Unconsumed plays in replayed games")
    report["replay"] = dict(counters)
    if gaps:
        report["replica_gaps"] = [gaps[k] for k in sorted(gaps)]
    report["replay_binary_sha256"] = sha256_file(tables.binary)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--limit", type=int, help="Replay the first N games. Scores always cover the full run.")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = json.dumps(audit(args.path, args.limit, args.batch, args.workers), indent=2)
    print(data)
    if args.out:
        args.out.write_text(data + "\n", encoding="utf-8")
