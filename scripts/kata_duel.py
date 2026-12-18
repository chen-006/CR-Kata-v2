"""Paired throughput evaluation against gate_sharp. This is independent of BT512.

By default all planned branches run to completion. With --timed every candidate
decision goes through the wall-clock-limited deployed API on the public packet.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import dataclasses
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import apex18m_decision as released
from runtime.apex18m_torch import Apex18MActor, init_seat_rng, sha256_file
from sim.crsim_vecenv_v2 import CrSimVecEnvV2
from train_cr.decks_v2 import load_decks, STANDARD, mutate_one


from runtime.search_inference import baseline, Forward, load_value
from runtime.kata_search import SearchConfig, SearchEngine, propose, evaluate_many
from runtime.public_tree import PublicTables, PublicTree


def schedule(split, seed, pairs, offset=0, mutate=False):
    """Same physical decks, shuffles and seat RNG across legs, policies trade sides."""
    decks = load_decks()
    order = np.random.default_rng(12172026).permutation(len(decks))
    pool = order[:540] if split == "dev" else order[540:720] if split == "select" else order[720:]
    for index in range(offset, offset + pairs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 0x414B]))
        left, right = (decks[i] for i in rng.choice(pool, 2, replace=False))
        if mutate:
            left, right = mutate_one(left, rng), mutate_one(right, rng)
        match_seed = int(rng.integers(1, 2**63))
        for candidate_seat in (0, 1):
            yield (index, candidate_seat, match_seed, left, right)


def result(rows):
    if not rows:
        return {}
    games = len(rows)
    v = np.array([row["result"] for row in rows])
    d = {}
    for row in rows:
        d.setdefault(row["pair"], []).append(row["result"])
    group = [sum(xx) / 2 for xx in d.values() if len(xx) == 2]
    return {"games": games, "wins": int((v > 0).sum()), "draws": int((v == 0).sum()),
            "losses": int((v < 0).sum()), "score": round(float(.5 + .5 * v.mean()), 6),
            "complete_pairs": len(group), "sweeps": group.count(1.), "swept": group.count(-1.)}


def paired_stats(rows, resamples=10000):
    """Bootstrap whole swap pairs. Test the sign of each non-tied pair."""
    groups = {}
    for row in rows:
        key = row["pair"]
        pair = groups.setdefault(key, {})
        seat = row["seat"]
        if seat not in (0, 1) or seat in pair or row["result"] not in (-1, 0, 1):
            raise ValueError("Invalid result or duplicate seat")
        if row["faults"] or row["refused"]:
            raise ValueError("Unclean match")
        pair[seat] = row
    if not groups or any(len(p) != 2 for p in groups.values()):
        raise ValueError("Missing paired games")
    scores = []
    for k in sorted(groups):
        a, b = groups[k][0], groups[k][1]
        if any(a[field] != b[field] for field in ("left", "right", "seed")):
            raise ValueError("Mismatched decks or seed")
        scores.append(.5 + .25 * (a["result"] + b["result"]))
    pairs = np.array(scores)
    rng = np.random.default_rng(20261217)
    boot = np.concatenate([rng.choice(pairs, (min(256, resamples-i), len(pairs))).mean(1)
                           for i in range(0, resamples, 256)])
    wins, losses = int((pairs > .5).sum()), int((pairs < .5).sum())
    n = wins + losses
    tail = sum(math.comb(n, j) for j in range(min(wins, losses)+1))
    return dict(paired_score_ci95=np.quantile(boot, [.025, .975]).tolist(),
                pair_sign_p=min(1., (2*tail)/(2**n)), resamples=resamples)


class TimedSeats:
    """Time only the candidate's decisions. gate_sharp has no clock restriction."""

    def __init__(self, stack, args, search, settings, n):
        if getattr(args, "isolated", False):
            if n != 1 or settings != baseline()[1]:
                raise ValueError("Use --envs 1 and the release settings with --isolated")
            from runtime.isolated_search import IsolatedSeat
            self.runtime = stack.enter_context(IsolatedSeat(
                search, device=args.device, threads=args.threads, graph=not args.eager,
                fast_bf16=args.fast_bf16, sim_workers=args.sim_workers))
            self.seats = [self.runtime]
            self.tables = PublicTables() if search.uses_tree else None
        else:
            self.runtime = stack.enter_context(SearchEngine(
                search, device=args.device, batch=n, settings=settings,
                fast_bf16=args.fast_bf16, graph=not args.eager, sim_workers=getattr(args, "sim_workers", 1)))
            self.seats = [self.runtime.new_seat(side=0, seed=0) for _ in range(n)]
            for seat in self.seats:
                stack.callback(seat.close)
            self.tables = self.runtime.tables
        self.pool = stack.enter_context(ThreadPoolExecutor(n)) if n > 1 else None
        self.file = stack.enter_context((Path(args.out) / "timed.jsonl").open("x"))
        self.times = []
        self.reasons, self.evals = Counter(), Counter()

    def reset(self, i, seed, side):
        self.seats[i].reset(seed=seed, side=side)

    def act(self, words, effects, indices, current, slots, tiles, plays, trace):
        n = len(self.seats)

        def decision(k):
            seat = self.seats[k % n]
            w, e = words[k], effects[k]
            start = time.perf_counter_ns()
            a, pos = seat.decide(w, e)
            elapsed = (time.perf_counter_ns()-start) / 1.e6
            return int(k), a, pos, elapsed, seat.reason, seat.last_evals

        outputs = self.pool.map(decision, indices) if self.pool else map(decision, indices)
        for k, a, pos, elapsed, reason, evals in outputs:
            game, side = int(current[k%n]), k//n
            w, e = words[k], effects[k]
            cap = self.runtime.config.evals
            if evals < 0 or (cap is not None and evals > cap):
                raise RuntimeError("Invalid evaluation count")
            self.times.append(elapsed)
            self.reasons[reason] += 1
            self.evals[evals] += 1
            event = [game, side, int(w[177]), a, pos, evals, reason, elapsed]
            if self.runtime.config.deep:
                event.append(self.seats[k % n].last_depth)
                if cap is None:
                    seat = self.seats[k % n]
                    event.extend([seat.last_roots, seat.last_waves, seat.last_policy, seat.stop_reason])
                elif self.runtime.config.q_filter:
                    event.append(self.seats[k % n].last_fast)
            self.file.write(json.dumps(event, separators=(",", ":"))+"\n")
            if a:
                legal, cells = released._public(w, e)
                if not legal[a-1] or (a <= 4 and not cells[a-1, pos]) or (a > 4 and pos):
                    raise RuntimeError("Illegal timed action")
                slots[k], tiles[k] = a, pos
                plays[side, k%n] += 1
                if trace:
                    trace_action(trace, game, side, w, e, a, pos)

    def summary(self):
        q = np.percentile(self.times, [50, 95, 99, 100]).round(3).tolist()
        return dict(calls=len(self.times), reasons=dict(self.reasons), evaluations=dict(self.evals),
                    decision_ms=dict(zip(("median", "p95", "p99", "max"), q)),
                    overruns=sum(t >= 250 for t in self.times))


def trace_action(trace, game, side, w, e, a, pos, act=None, tile=None):
    event = [game, side, int(w[177]), int(w[186]), [int(i) for i in w[179:185]],
             [int(i & 65535) for i in w[1:6]], a, pos,
             act.tolist() if act is not None else None,
             tile.max(-1).tolist() if tile is not None else None,
             e[a-1, pos].view(np.int8).tolist() if a <= 4 else []]
    trace.write(json.dumps(event, separators=(",", ":"))+"\n")


def play(args, candidate=None, hook=None):
    with ExitStack() as stack:
        return _play(stack, args, candidate, hook)


def settings_for_run(args):
    """Default to one guarded seat for adaptive duels and retain legacy fixed defaults."""
    args = copy(args)
    adaptive = getattr(args, "adaptive", False)
    if args.envs is None:
        args.envs = 1 if adaptive or getattr(args, "isolated", False) else 32
    if getattr(args, "isolated", None) is None:
        args.isolated = adaptive and args.envs == 1
    if args.isolated and args.envs != 1:
        raise ValueError("A guarded duel needs --envs 1")
    if args.threads is None:
        args.threads = 4 if adaptive and args.device == "cpu" else 1
    if getattr(args, "sim_workers", None) is None:
        args.sim_workers = 2 if adaptive and args.envs == 1 else 1
    if adaptive:
        opts = json.loads(args.search or "{}")
        if "evals" in opts or "time_ms" in opts:
            raise ValueError("Use --time-ms alone for the adaptive budget")
        args.timed = True
        opts.update(evals=None, time_ms=args.time_ms)
        # Match the adaptive bot's default CUDA arithmetic. A benchmark
        # may still explicitly opt out using the search JSON.
        opts.setdefault("fast_fp16", args.device == "cuda")
        args.search = json.dumps(opts)
    return args


def _play(stack, args, candidate, hook):
    args = settings_for_run(args)
    model_file, gate = baseline()
    torch.set_num_threads(args.threads)
    if args.timed and (args.tf32 or candidate is not None):
        raise ValueError("Timed mode takes a SearchConfig and uses the published actor precision")
    if args.device == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.fast_bf16 and args.tf32:
        raise ValueError("Select at most one reduced precision mode")
    model = Apex18MActor(model_file, device=args.device, fast_bf16=args.fast_bf16 and not args.timed,
                         compensated_bf16=False if args.tf32 else None)
    forward = Forward(model, args.graph)
    choose_gate = released.choose
    if candidate is None:
        cfg = dataclasses.replace(gate, **json.loads(args.settings))
        def candidate(w, e, a, t, legal, cells, state, gen):
            return choose_gate(w, e, a, t, legal, cells, state, cfg, gen)
    games = list(schedule(args.split, args.seed, args.pairs, args.offset, args.mutate))
    n = min(args.envs, len(games))
    search = SearchConfig(**json.loads(args.search)) if args.search else None
    if search and search.deep and not args.timed:
        raise ValueError("Use --timed for the multi-layer search")
    if getattr(args, "isolated", False) and not args.timed:
        raise ValueError("Use --timed to measure an isolated seat")
    if n < 1:
        raise ValueError("Empty evaluation")
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    if (out_path / "run.json").exists():
        raise FileExistsError(f"Use a new evaluation directory: {out_path}")
    timed = None
    tables = None
    if args.timed:
        timed = TimedSeats(stack, args, search or SearchConfig(evals=0), cfg, n)
        tables = timed.tables
        search = None
    if search and search.evals < 2:
        search = None
    counters = dict(plays=0, skipped=0, plans=0, simulations=0, changed=0, switched=0, bad=0, waited=0)
    if search:
        tables = PublicTables()
        trees = [PublicTree(tables) for _ in range(n)]
        for tree in trees:
            stack.callback(tree.close)
        value = Forward(load_value(args.device, fast=args.tf32, fast_bf16=args.fast_bf16),
                        args.value_graph, value=True)
        executor = stack.enter_context(ThreadPoolExecutor(args.workers)) if args.workers > 1 else None
    info = dict(config=vars(args), actor_sha256=sha256_file(model_file), baseline=gate.encode(),
                torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
    dependencies = [Path(__file__).resolve(), *(ROOT / "runtime").glob("*.py"),
                    ROOT / "sim/build/tables_17.456.261210.bin",
                    ROOT / ("sim/build/libcrsim_v2.dll" if sys.platform == "win32"
                            else "sim/build/libcrsim_v2.so"),
                    ROOT / "weights/decision.json", model_file]
    if tables:
        dependencies += [tables.binary, ROOT / "weights/actor_u008100.npz",
                         ROOT / "weights/aux_heads_u008100.npz"]
        if timed and timed.runtime.config.q_filter:
            dependencies.append(ROOT / "runtime/action_value.npz")
        if timed and timed.runtime.config.compact_replies:
            dependencies.append(ROOT / "runtime/reply.npz")
    info["sha256"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(dependencies)}
    with (out_path / "run.json").open("x") as run_info:
        json.dump(info, run_info, indent=2)
    print(json.dumps(info), flush=True)
    gen = torch.Generator(device="cpu")
    start = time.monotonic()
    rows, steps, seats = [], 0, 0
    times = np.zeros(4)
    current = np.arange(n)
    ticks = np.zeros(n, np.int32)
    ids = [0] * (2*n)
    is_new = np.zeros(2*n, bool)
    plays = np.zeros((2, n), np.int32)
    waste = np.zeros((2, n), np.float64)
    trace = stack.enter_context((out_path / "plays.jsonl").open("x")) if args.trace else None
    details = stack.enter_context((out_path / "search.jsonl").open("x")) if args.trace and search else None
    with (out_path / "games.jsonl").open("x", buffering=1) as log, CrSimVecEnvV2(
        n, decision_ticks=5, num_threads=args.workers, auto_reset=False, include_privileged=False,
        enable_god_ghost=False, ghost_idle_mode=1, ghost_horizon=60
    ) as env:
        def stage(i, j):
            if j < len(games):
                _, _, seed, left, right = games[j]
                env.set_env_decks(i, left.spec(STANDARD), right.spec(STANDARD))
                env.set_env_next_seed(i, seed)

        def reset(i):
            j = current[i]
            if j < len(games):
                _, side, seed, _, _ = games[j]
                ids[i], ids[n+i] = init_seat_rng(seed, 0), init_seat_rng(seed, 1)
                is_new[i], is_new[n+i] = side == 0, side == 1
                if search:
                    trees[i].reset(side)
                if timed:
                    timed.reset(i, seed, side)
                ticks[i] = 0
                plays[:, i] = 0
                waste[:, i] = 0
                stage(i, j + n)

        for i in range(n):
            stage(i, i)
        env.reset()
        pack = env.pack_v4()
        for i in range(n):
            reset(i)
        slots = np.zeros(2*n, np.int32)
        tiles = np.zeros(2*n, np.int32)
        while len(rows) < len(games):
            t0 = time.monotonic()
            active = current < len(games)
            if np.any(pack.fault[active]):
                raise RuntimeError(f"Simulator fault: {pack.fault.tolist()}")
            w, e = pack.packed, pack.oracle
            if np.any(w[:, 88:104]) or np.any(w[:, 368:384] != 0xffffffff) or np.any(w[:, 3200:]):
                raise RuntimeError("Unexpected private data")
            both = np.tile(active, 2)
            eligible = ((w[:, 176] & 63) != 0) & both
            idx = np.flatnonzero(eligible & ~is_new if timed else eligible)
            slots.fill(0)
            tiles.fill(0)
            if len(idx):
                act, tile = forward(w[idx], e[idx])
            t1 = time.monotonic()
            for k in np.flatnonzero(~eligible):
                ids[k] = released._split(ids[k])[0]
            if timed:
                timed.act(w, e, np.flatnonzero(is_new & both), current, slots, tiles, plays, trace)
            plans, keys = [], []
            if search:
                for k in np.flatnonzero(is_new & np.tile(active, 2)):
                    trees[k % n].observe(w[k])
            if len(idx):
                legals = ((w[idx, 176, None] >> np.arange(6, dtype=np.uint32)) & 1).astype(bool)
                masks = np.unpackbits(w[idx, 104:176].view("u1"), axis=1, bitorder="little").reshape(-1, 4, 576).astype(bool)
                for j, k in enumerate(idx):
                    k = int(k)
                    params = (w[k], e[k], act[j], tile[j], legals[j], masks[j], ids[k])
                    if is_new[k]:
                        a, pos, ids[k] = candidate(*params, gen)
                        if search and a:
                            counters["plays"] += 1
                            if trees[k % n].ready:
                                plan = propose(*params[:-1], (a, pos), search, gate.finish,
                                               revealed=search.replies and trees[k % n].all_revealed)
                                if plan:
                                    keys.append(k)
                                    plans.append(plan)
                            else:
                                counters["skipped"] += 1
                    else:
                        a, pos, ids[k] = choose_gate(*params, gate, gen)
                    slots[k], tiles[k] = a, pos
            if plans:
                outputs = evaluate_many(value, [trees[k % n] for k in keys], plans, executor,
                                        actor=forward, cfg=search)
                for k, plan, ((a, pos), values, status) in zip(keys, plans, outputs):
                    counters["plans"] += 1
                    counters["simulations"] += len(values)
                    counters["reply_evals"] = counters.get("reply_evals", 0) + plan.extra
                    counters["changed"] += int((a, pos) != plan.fallback)
                    counters["switched"] += int(a != plan.fallback[0])
                    counters["waited"] += int(a == 0)
                    counters["bad"] += int(np.sum(status < 0))
                    if details:
                        event = (int(current[k%n]), int(w[k,177]), plan.actions.tolist(),
                                 plan.priors.tolist(), values.tolist(), status.tolist(), [a,pos])
                        details.write(json.dumps(event, separators=(",",":"))+"\n")
                    slots[k], tiles[k] = a, pos
            for j, k in enumerate(idx):
                a, pos = int(slots[k]), int(tiles[k])
                if not a:
                    continue
                if not legals[j,a-1] or (a <= 4 and not masks[j,a-1,pos]) or (a > 4 and pos):
                    raise RuntimeError("Illegal sampled action")
                if search and is_new[k]:
                    trees[k % n].commit(a, pos)
                plays[k//n, k%n] += 1
                if trace:
                    trace_action(trace, int(current[k%n]), int(k//n), w[k], e[k], a, pos, act[j], tile[j])
            if hook:
                hook(pack, current, idx, slots, tiles, is_new, act if len(idx) else None, tile if len(idx) else None)
            t2 = time.monotonic()
            pack = env.step_v4(slots[:n], tiles[:n], slots[n:], tiles[n:], out=pack)
            t3 = time.monotonic()
            times[:3] += [t1-t0, t2-t1, t3-t2]
            seats += int(eligible.sum())
            steps += int(active.sum())
            ticks[active] += 5
            if (not np.all(pack.accepted[active]) or np.any(pack.fault[active]) or np.any(ticks[active] > 7200)):
                raise RuntimeError("Invalid game: refused action, simulator fault or timeout")
            meta = pack.meta
            waste[0] += meta["blue_wasted_elixir"]
            waste[1] += meta["red_wasted_elixir"]
            for i in np.flatnonzero(meta["done"] & active):
                i = int(i)
                game = int(current[i])
                idx_pair, side, seed, left, right = games[game]
                victory = int(meta["winner"][i]) * (1 - 2 * side)
                row = dict(game=game, pair=idx_pair, seat=side, seed=seed, result=victory,
                           left=left.deck_id, right=right.deck_id, archetypes=[left.archetype_id, right.archetype_id],
                           ticks=int(meta["tick"][i]), hp=meta["curr_towers_hp"][i].tolist(), plays=plays[:,i].tolist(),
                           wasted=waste[:,i].tolist(), faults=0, refused=0)
                rows.append(row)
                print(json.dumps(row, separators=(",", ":")), file=log)
                current[i] += n
                reset(i)
            if steps == n or (steps // n) % args.log_every == 0 and (steps % n < int(active.sum())):
                print(round(time.monotonic()-start, 1), "sec", steps, "steps", seats, "inferences",
                      "fwd/policy/sim", times[:3].round(2), result(rows), counters if search else "", flush=True)
    summary = {"search": timed.summary() if timed else counters, **result(rows), **paired_stats(rows),
               "elapsed": round(time.monotonic()-start, 3),
               "inferences": seats, "steps": steps, "times": times[:3].tolist()}
    print("DONE", json.dumps(summary), flush=True)
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2))
    return rows


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=71431)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--envs", type=int, help="Concurrent games, default 1 adaptive/isolated, 32 otherwise")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, help="Default 4 on adaptive CPU, 1 otherwise")
    ap.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    ap.add_argument("--graph", type=int, default=0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--fast-bf16", action="store_true",
                    help="Use fast BF16 on the candidate in timed mode or both policies in throughput mode")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--timed", action="store_true", help="Use SearchSeat.decide with a deadline")
    ap.add_argument("--adaptive", action="store_true", help="Apex search with a time-only budget")
    ap.add_argument("--time-ms", type=float, default=250., help="External time limit for --adaptive")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--isolated", action="store_true", dest="isolated",
                      help="Independent deadline process (default for a single adaptive game)")
    mode.add_argument("--shared", action="store_false", dest="isolated",
                      help="Use in-process inference with a soft deadline")
    ap.set_defaults(isolated=None)
    ap.add_argument("--sim-workers", type=int, help="Default 2 for a single adaptive game, 1 otherwise")
    ap.add_argument("--eager", action="store_true", help="Disable CUDA graphs for the timed candidate")
    ap.add_argument("--mutate", action="store_true")
    ap.add_argument("--search", help="JSON SearchConfig overrides, omit for no search")
    ap.add_argument("--value-graph", type=int, default=0)
    ap.add_argument("--settings", default="{}")
    ap.add_argument("--split", choices=["dev","select","test"], default="dev")
    ap.add_argument("--log-every", type=int, default=250)
    return ap


if __name__ == "__main__":
    play(parser().parse_args())
