"""Measure multiple time budgets on identical public opening histories.

Inputs are an existing timed, traced kata_duel run. The referee replays both
sides. Each seat follows only its own released actions. No newly proposed
action is committed and no game outcome enters the measurement.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import apex18m_decision as policy
from runtime.crsim_v4_min import CrSimV4Engine, CrSimV4Battle, Deck, I
from runtime.isolated_search import _PendingTree
from runtime.kata_search import SearchConfig, SearchEngine
from scripts.kata_duel import schedule


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def standard(deck):
    return Deck((I*8)(*deck.card_ids), (I*8)(), 0, 11, 11, 0)


def measure(seat, w, e, ms):
    t = time.perf_counter_ns()
    slot, pos = seat.decide(w, e, time_ms=ms)
    elapsed = (time.perf_counter_ns()-t) / 1.e6
    legal, cells = policy._public(w, e)
    if slot and (not legal[slot-1] or (slot <= 4 and not cells[slot-1, pos]) or (slot > 4 and pos)):
        raise ValueError("Illegal proposal")
    return dict(budget=ms, slot=slot, tile=pos, elapsed=elapsed, evals=seat.last_evals,
                roots=seat.last_roots, waves=seat.last_waves, policy=seat.last_policy,
                depth=seat.last_depth, reason=seat.reason, stop=seat.stop_reason)


def profile(path, budgets, engine, referee):
    cfg = json.loads((path / "run.json").read_bytes())["config"]
    if not cfg.get("timed") or not cfg.get("trace"):
        raise ValueError("Use a timed --trace run")
    games = schedule(cfg["split"], cfg["seed"], cfg["pairs"], cfg["offset"], cfg["mutate"])
    actions = defaultdict(list)
    for row in lines(path / "plays.jsonl"):
        actions[row[0], row[2]].append(row)
    # Freeze the sample before producing any timings. Include attempted but
    # incomplete comparisons so a slow device cannot skip expensive turns.
    targets = {(r[0], r[1], r[2]) for r in lines(path / "timed.jsonl")
               if r[5] or r[6] == "search"}
    if not targets:
        raise ValueError("No recorded search opportunities")
    samples = []
    for game, (_, side, seed, left, right) in enumerate(games):
        ticks = [t for g, s, t in targets if (g, s) == (game, side)]
        if not ticks:
            continue
        with ExitStack() as stack:
            battle = stack.enter_context(CrSimV4Battle(referee))
            battle.init_paired_deck(seed, standard(left), standard(right))
            seats = {}
            for ms in budgets:
                seat = engine.new_seat(side=side, seed=seed)
                stack.callback(seat.close)
                seat.tree = _PendingTree(seat.tree)
                seats[ms] = seat
            for tick in range(0, max(ticks)+1, 5):
                w, e, fault = battle.extract_obs_v4_public(side)
                if fault or w[177] != tick:
                    raise ValueError("Inconsistent public observation")
                key = game, side, tick
                if key in targets:
                    targets.remove(key)
                    digest = hashlib.sha256(w.tobytes()+e.tobytes()).hexdigest()
                    # Rotate which budget runs first on each packet.
                    i = len(samples) % len(budgets)
                    runs = [measure(seats[b], w, e, b) for b in budgets[i:]+budgets[:i]]
                    samples.append(dict(game=game, side=side, tick=tick, packet=digest, runs=runs))
                else:
                    # The released sampler advances once on every tick including WAIT.
                    for seat in seats.values():
                        seat.state = policy._split(seat.state)[0]
                        seat.last_tick = tick
                        if not seat.tree.observe(w):
                            raise ValueError("Lost public history")
                for row in sorted(actions[game, tick], key=lambda r: r[1]):
                    if row[1] == side:
                        if (row[3] != w[186] or row[4] != w[179:185].tolist() or
                                row[5] != (w[1:6] & 65535).tolist()):
                            raise ValueError("Mismatched replay")
                        for seat in seats.values():
                            if not seat.tree.tree.commit(*row[6:8]):
                                raise ValueError("Public move rejected")
                    if not battle.submit_action(row[1], *row[6:8])[0]:
                        raise ValueError("Referee rejected move")
                if tick != max(ticks):
                    battle.step(5)
    if targets:
        raise ValueError("Incomplete schedule")
    return samples


def summarize(samples, budgets):
    summary = {}
    for ms in budgets:
        rows = [r for s in samples for r in s["runs"] if r["budget"] == ms]
        times = np.array([r["elapsed"] for r in rows])
        summary[ms] = dict(positions=len(rows), mean_evals=round(sum(r["evals"] for r in rows)/len(rows), 2),
                           max_evals=max(r["evals"] for r in rows),
                           depths=dict(Counter(r["depth"] for r in rows)),
                           ms=np.percentile(times, [50, 95, 99, 100]).round(3).tolist(),
                           over_budget=int((times >= ms).sum()), over_250=int((times >= 250).sum()))
    return summary


def main(args):
    budgets = args.budgets
    if len(set(budgets)) != len(budgets) or min(budgets) <= 0 or max(budgets) > 250:
        raise ValueError("Use distinct positive budgets up to 250 ms")
    cuda = args.device == "cuda"
    torch.set_num_threads(args.threads or (1 if cuda else 4))
    cfg = SearchConfig.adaptive(time_ms=max(budgets), fast_fp16=cuda)
    with SearchEngine(cfg, device=args.device, sim_workers=args.sim_workers,
                      fast_bf16=args.fast_bf16) as engine, CrSimV4Engine() as referee:
        samples = profile(args.path, budgets, engine, referee)
        result = dict(device=torch.cuda.get_device_name() if cuda else "cpu", torch=torch.__version__,
                      config=asdict(cfg), fast_bf16=args.fast_bf16, threads=torch.get_num_threads(),
                      sim_workers=args.sim_workers, calibration=asdict(engine.calibration),
                      summary=summarize(samples, budgets), samples=samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
    print("result", json.dumps(result["summary"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--sim-workers", type=int, default=2)
    parser.add_argument("--fast-bf16", action="store_true")
    parser.add_argument("--budgets", nargs="+", type=int, default=[80, 140, 200, 250])
    main(parser.parse_args())
