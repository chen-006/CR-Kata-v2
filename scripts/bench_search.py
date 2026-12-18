"""Measure decisions and total time including public observation extraction.

Every run plays both seats, using one public replica and RNG per seat. Boards can
diverge across configurations. CPU or GPU model warm-up is reported separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from threading import Barrier
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.apex18m_decision import _public
from runtime.crsim_v4_min import CrSimV4Engine, CrSimV4Battle, I, Deck
from runtime.kata_search import SearchConfig, SearchEngine


def deck(cards):
    return Deck((I * 8)(*cards), (I * 8)(), 0, 11, 11, 0)


def play(game, args, runtime, tables, barrier=None, isolated=None):
    records = []
    seed = args.seed + game
    if isolated:
        seats = isolated
        for i, seat in enumerate(seats):
            seat.reset(side=i, seed=seed)
    else:
        seats = [runtime.new_seat(seed=seed, side=i) for i in range(2)]
    clock = time.monotonic_ns if isolated else time.perf_counter_ns
    try:
        with CrSimV4Battle(tables) as battle:
            battle.init_paired_deck(seed, deck([21, 30, 37, 53, 59, 84, 93, 106]),
                                    deck([15, 44, 46, 91, 94, 98, 113, 124]))
            # Concurrent load tests start the first wave together, after
            # allocating the seats and match engines for all of those games.
            if barrier is not None:
                barrier.wait(timeout=60.)
            for step in range(args.steps):
                if battle.is_over():
                    break
                commands = []
                for i, seat in enumerate(seats):
                    begin = clock()
                    w, e, fault = battle.extract_obs_v4_public(i)
                    if fault:
                        raise RuntimeError("Observer fault")
                    tick = int(w[177])
                    # During the engine's end-of-game animation the public
                    # packet stays frozen at the last physical tick.
                    if tick < 5 * step or not (w[181] and w[184]):
                        return records
                    if tick != 5 * step:
                        raise RuntimeError("Unexpected match tick")
                    legal, cells = _public(w, e)
                    t0 = clock()
                    if args.budget_from_read:
                        # The host knows when packet extraction began. Deduct
                        # that time before calling the public decision API.
                        if isolated:
                            slot, pos = seat.decide(w, e, started_ns=begin)
                        else:
                            left = max(.001, args.time_ms - (t0-begin)/1.e6)
                            slot, pos = seat.decide(w, e, time_ms=left)
                        if slot and (not legal[slot-1] or
                                     (not cells[slot-1, pos] if slot <= 4 else pos != 0)):
                            raise RuntimeError("Action does not match the external mask")
                    else:
                        move = seat.act(w, e, tick, (), legal, cells)
                        slot, pos = (0, 0) if move is None else (move[0]+1, move[1])
                    end = clock()
                    cap = (seat if isolated else runtime).config.evals
                    if seat.last_evals < 0 or (cap is not None and seat.last_evals > cap):
                        raise RuntimeError("Search exceeded the evaluation limit")
                    records.append(dict(game=game, tick=tick, side=i, ms=(end-t0)/1.e6,
                                        total_ms=(end-begin)/1.e6, slot=slot, tile=pos,
                                        evaluations=seat.last_evals, reason=seat.reason))
                    if (runtime and runtime.config.deep) or (isolated and seat.config.deep):
                        records[-1].update(depth=seat.last_depth, compact=seat.last_fast,
                                           apex=seat.last_evals-seat.last_fast)
                        if args.adaptive:
                            records[-1].update(roots=seat.last_roots, waves=seat.last_waves,
                                               policies=seat.last_policy, stop=seat.stop_reason)
                    commands.append((slot, pos))
                for i, (slot, pos) in enumerate(commands):
                    if slot and not battle.submit_action(i, slot, pos)[0]:
                        raise RuntimeError(f"Rejected action at tick {tick}")
                battle.step(5)
        return records
    finally:
        if not isolated:
            for seat in seats:
                seat.close()


def measure(args):
    if args.isolated is None:
        args.isolated = args.adaptive and args.parallel == 1
    if args.threads is None:
        args.threads = (4 if args.device == "cpu" else 1) if args.adaptive else 3
    if args.sim_workers is None:
        args.sim_workers = 2 if args.adaptive and args.parallel == 1 else 1
    if min(args.games, args.parallel, args.steps, args.threads) < 1:
        raise ValueError("Games, parallelism, steps and threads must be positive")
    torch.set_num_threads(args.threads)
    options = json.loads(args.config)
    if args.adaptive:
        options.setdefault("fast_fp16", args.device == "cuda")
    if args.time_ms is None:
        args.time_ms = 250. if args.adaptive else 205.
    cfg = SearchConfig(evals=None if args.adaptive else args.evals, time_ms=args.time_ms, **options)
    args.evals = cfg.evals
    start = time.monotonic()
    workers = min(args.games, args.parallel)
    with ExitStack() as stack:
        options = dict(device=args.device, graph=not args.eager, fast_bf16=args.fast_bf16,
                       sim_workers=args.sim_workers)
        isolated = runtime = None
        if args.isolated:
            if args.parallel != 1:
                raise ValueError("Use --parallel 1 for the isolated single-game benchmark")
            from runtime.isolated_search import IsolatedSeat
            args.budget_from_read = True
            isolated = [stack.enter_context(IsolatedSeat(cfg, threads=args.threads, **options))
                        for _ in range(2)]
            device = isolated[0].device
        else:
            runtime = stack.enter_context(SearchEngine(cfg, batch=workers, **options))
            device = runtime.device
        meta = dict(config=vars(args), init_ms=round((time.monotonic()-start)*1000, 2),
                    device=device, torch=torch.__version__, cpu_threads=torch.get_num_threads(),
                    leaf_batch_ms=runtime.leaf_ms if runtime else None,
                    leaf_batch=runtime.chunk if runtime else None)
        print(json.dumps(meta), flush=True)
        with CrSimV4Engine() as tables:
            ready = Barrier(workers) if workers > 1 else None

            def run(i):
                return play(i, args, runtime, tables, ready if i < workers else None, isolated)
            if workers == 1:
                records = [r for i in range(args.games) for r in run(i)]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    records = [r for game in pool.map(run, range(args.games)) for r in game]
    out = dict(calls=len(records), reasons=dict(Counter(x["reason"] for x in records)),
               evaluations=dict(Counter(x["evaluations"] for x in records)),
               overruns=sum(x["ms"] >= 250 for x in records),
               total_overruns=sum(x["total_ms"] >= 250 for x in records))
    if cfg.deep:
        active = [x for x in records if x["depth"] or x["evaluations"] or
                  x["reason"] not in ("forced", "gate", "desync")]
        out["searches"] = len(active)
        out["depths"] = dict(Counter(x["depth"] for x in active))
        if cfg.evals is None:
            out["above_128"] = sum(x["evaluations"] > 128 for x in active)
            out["max_evals"] = max((x["evaluations"] for x in active), default=0)
        else:
            out["full_budget"] = sum(x["evaluations"] == cfg.evals for x in active)
        out["mean_evals"] = {field: round(float(np.mean([x[field] for x in active])), 2)
                             for field in ("compact", "apex") if active}
    for label, rows in (("all", records), ("search", [x for x in records if x["evaluations"]])):
        if rows:
            for metric in ("ms", "total_ms"):
                q = np.percentile([x[metric] for x in rows], [50, 95, 99, 100])
                out[label+"_"+metric] = dict(zip(("median", "p95", "p99", "max"), q.round(3).tolist()))
    print(json.dumps(out), flush=True)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(**meta, summary=out, decisions=records)))
    if out["total_overruns"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, help="Default 3 fixed, 4 adaptive CPU or 1 adaptive CUDA")
    p.add_argument("--sim-workers", type=int, help="Independent rollout workers per seat")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--parallel", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evals", type=int, default=8)
    mode.add_argument("--adaptive", action="store_true", help="Choose search width and depth by time")
    p.add_argument("--time-ms", type=float, help="Default 250 for adaptive, 205 otherwise")
    p.add_argument("--budget-from-read", action="store_true",
                   help="Charge extraction and mask preparation against the per-turn time budget")
    runtime = p.add_mutually_exclusive_group()
    runtime.add_argument("--isolated", dest="isolated", action="store_true",
                         help="Spawn one process per seat (default for a single adaptive game)")
    runtime.add_argument("--shared", dest="isolated", action="store_false",
                         help="In-process inference with a soft deadline")
    p.set_defaults(isolated=None)
    p.add_argument("--seed", type=int, default=46551)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--fast-bf16", action="store_true")
    p.add_argument("--out")
    p.add_argument("--config", default="{}")
    measure(p.parse_args())
