"""Custom paired comparison on exactly three Wave-3 opponents.

Run from the search repository with --bt pointing to an extracted Wave-3
installation. No calibration games or benchmark score are loaded. The V4
candidate runs through its public, timed API. The referee, examiner agent
factory, five-tick geometry and paired seeds are from the original package.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic_ns, perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.kata_search import SearchConfig, SearchEngine


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(events):
    times = np.array([x[-2:] for x in events])
    search = [x for x in events if x[5] or x[7] not in ("forced", "gate")]
    return dict(calls=len(events), attempted=len(search),
                evaluations=dict(Counter(e[5] for e in search)),
                small_network=dict(Counter(e[8] for e in search)),
                depths=dict(Counter(e[6] for e in search)),
                reasons=dict(Counter(e[7] for e in events)),
                ms=np.percentile(times, [50, 95, 99, 100], axis=0).round(3).T.tolist(),
                over_250=(times >= 250).sum(0).tolist())


def main(args):
    isolated = args.isolated if args.isolated is not None else args.adaptive
    if args.ms is None:
        args.ms = 250. if isolated and args.adaptive else 215.
    if args.workers is None:
        args.workers = 2 if isolated else 1
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = args.bt.resolve() / "clash-royale"
    os.chdir(base)
    sys.path.insert(0, str(base))
    from arena.kata_v2_eval import ladder_v2 as L
    from arena.kata_v2_eval.runner_v4 import PairedRunner, CrSimV2BattleHandle
    from arena.bt_ruler import CardAction
    L.configure()
    if args.memory:
        torch.cuda.set_per_process_memory_fraction(args.memory, 0)
    emulate = torch.cuda.get_device_capability()[0] < 8 and "r3" in args.opponents
    if emulate:
        # SM 7.5 lacks CUDA BF16-input, FP32-output GEMM. Match the floating
        # operand rounding of Wave-3's CPU path, with TF32 disabled by L.
        # This only applies to R3's primitives inside this benchmark process.
        from arena.kata_runtime import torch_primitives, torch_heads, torch_planner
        def compatible_mm(x, y, bf16=False):
            if bf16:
                x, y = x.bfloat16(), y.bfloat16()
            return x.float() @ y.float()
        for module in (torch_primitives, torch_heads, torch_planner):
            module.matmul = compatible_mm
        print("R3 using BF16-rounded inputs and FP32 GEMM", flush=True)
    names = dict(golem=L.LATEST, r3=L.R3, ppo=L.PPO)
    labels = {"auto": "apex_auto"} if args.adaptive else {n: "deep_" + str(n) for n in args.budgets}
    opts = json.loads(args.config)
    cfg = SearchConfig(evals=None if args.adaptive else max(labels), deep=True, time_ms=args.ms,
                       fast_fp16=not args.full_precision, **opts)
    local = threading.local()
    get_obs = CrSimV2BattleHandle.extract_obs_v4_public

    def timed_obs(self, *params, **kwargs):
        local.start = perf_counter()
        local.started_ns = monotonic_ns()
        return get_obs(self, *params, **kwargs)

    class Seat:
        def __init__(self, budget, spec, index):
            self.agent_id = labels[budget]
            self.budget = budget
            self.spec = spec
            self.index = index

        def reset(self, *, side, deck, seed, match_meta):
            if isolated:
                self.seat = engine
                self.seat.reset(side=side, seed=seed)
            else:
                self.seat = engine.new_seat(side=side, seed=seed)

        def act_obs_v4_public(self, words, effects, tick, hand_names):
            t = perf_counter()
            left = max(.001, cfg.time_ms - 1000*(t-local.start))
            cap = None if args.adaptive else self.budget
            if isolated:
                slot, pos = self.seat.decide(words, effects, evals=cap, started_ns=local.started_ns)
            else:
                slot, pos = self.seat.decide(words, effects, evals=cap, time_ms=left)
            if 1 <= slot <= 4:
                act = CardAction(tick, hand_names[slot-1], pos % 18, pos // 18, hand_slot=slot-1)
            elif slot:
                act = CardAction(tick, "", 0, 0, kind="ability", ability_target_id=slot-5)
            else:
                act = None
            end = perf_counter()
            assert self.seat.last_evals >= 0 and (cap is None or self.seat.last_evals <= cap)
            event = [self.index, self.spec.slot, tick, slot, pos,
                     self.seat.last_evals, self.seat.last_depth, self.seat.reason, self.seat.last_fast,
                     round(1000*(end-t), 5), round(1000*(end-local.start), 5)]
            if args.adaptive:
                event[-2:-2] = [self.seat.last_roots, self.seat.last_waves,
                                self.seat.last_policy, self.seat.stop_reason]
            events[self.budget].append(event)
            return slot, pos, act

        def close(self):
            if not isolated and hasattr(self, "seat"):
                self.seat.close()

    stamp = dict(config=asdict(cfg), budgets=list(labels), offset=args.offset, pairs=args.pairs,
                 isolated=isolated, sim_workers=args.workers,
                 r3_fp32_accumulation_fallback=emulate,
                 hardware=torch.cuda.get_device_name(), torch=torch.__version__,
                 sources={str(x.relative_to(ROOT)): sha(x) for x in
                          [Path(__file__).resolve(), *sorted((ROOT/"runtime").glob("*.py")),
                           *sorted((ROOT/"runtime").glob("*.npz")),
                           ROOT/"sim/build/libcrsearch.so", *sorted((ROOT/"weights").glob("*.npz"))]
                          if x.is_file()})
    print("config", stamp["config"], flush=True)
    t0 = perf_counter()
    width = 2*args.pairs*len(labels)
    if not 1 <= width <= 16:
        raise ValueError("A wave must contain 1..16 games")
    if isolated:
        from runtime.isolated_search import IsolatedSeat
        runtime = IsolatedSeat(cfg, device="cuda", threads=1, sim_workers=args.workers)
    else:
        runtime = SearchEngine(cfg, device="cuda", batch=width, sim_workers=args.workers)
    with runtime as engine, \
            patch.object(CrSimV2BattleHandle, "extract_obs_v4_public", timed_obs):
        print("ready", round(perf_counter()-t0, 2), "isolated" if isolated else engine.leaf_ms, flush=True)
        if not isolated and engine.calibration is not None:
            stamp["calibration"] = asdict(engine.calibration)
            print("calibration", stamp["calibration"], flush=True)
        for key in args.opponents:
            rival = names[key]
            clusters, seeds, schedule = {}, {}, []
            events = {n: [] for n in labels}
            for n, cid in labels.items():
                cs, draws = L.schedule(cid, rival, args.offset+args.pairs, L.POOL.index(rival))
                clusters[n] = cs[args.offset:]
                for c in clusters[n]:
                    for spec in c.specs:
                        schedule.append((n, spec, c.cluster_index))
                        seeds[spec.match_key] = draws[spec.match_key]
            schedule.sort(key=lambda job: (job[2], job[1].slot, job[0]))
            started = perf_counter()
            print("begin", key, len(schedule), flush=True)
            with L.engine("deep", gpu_ppo=True) as (cohort, make):
                make(rival).close()
                with PairedRunner(policy_seeds=seeds, decision_ticks=5, max_ticks=7200,
                                  v5_examiner_input=L.geometry) as runner:
                    def play(job):
                        n, spec, index = job
                        def agent(aid):
                            if aid != labels[n]:
                                return make(aid)
                            return Seat(n, spec, index)
                        record = L.ruler.bt._run_spec_safe(runner, spec, agent_factory=agent,
                                                           record_actions=True)
                        if record.get("error_detail"):
                            print("fault", key, n, index, spec.slot, record["error_detail"], flush=True)
                        return record

                    if isolated:
                        # A single pre-warmed worker serves one game at a time.
                        # Creating a new GPU process for every parallel seat
                        # would duplicate its model and graph buffers.
                        data = []
                        for job in schedule:
                            data.extend(cohort.map(play, [job]))
                            print("played", key, job[2], job[1].slot, flush=True)
                    else:
                        data = cohort.map(play, schedule)
                    data = json.loads(json.dumps(data, allow_nan=False))
            for n, cid in labels.items():
                games = [r for job, r in zip(schedule, data) if job[0] == n]
                scores = L.check_rows(games, clusters[n], seeds, cid)
                ev = sorted(events[n], key=lambda row: row[:3])
                if len(ev) != L.ruler.decisions(games):
                    raise RuntimeError("Missing decision events")
                info = summarize(ev)
                info.update(points=sum(scores), games=len(scores), seconds=round(perf_counter()-started, 3))
                print("result", key, n, json.dumps(info), flush=True)
                prefix = out / f"{key}_{n}"
                L.atomic(prefix.with_suffix(".jsonl"), games, lines=True)
                L.atomic(prefix.with_suffix(".timed.jsonl"), ev, lines=True)
                L.atomic(prefix.with_suffix(".json"), dict(**stamp, summary=info,
                         opponent=rival, candidate=cid, budget=n,
                         games_sha=sha(prefix.with_suffix(".jsonl")),
                         timed_sha=sha(prefix.with_suffix(".timed.jsonl"))))
    print("finished", round(perf_counter()-t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opponents", nargs="+", choices=["golem", "r3", "ppo"],
                   default=["golem", "r3", "ppo"])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--budgets", nargs="+", choices=[64, 128], type=int, default=[64, 128])
    mode.add_argument("--adaptive", action="store_true", help="Time-controlled Apex search")
    runtime = p.add_mutually_exclusive_group()
    runtime.add_argument("--isolated", dest="isolated", action="store_true",
                         help="Run games sequentially with a worker deadline (default for --adaptive)")
    runtime.add_argument("--shared", dest="isolated", action="store_false",
                         help="Run concurrent games in one process with a soft deadline")
    p.set_defaults(isolated=None)
    p.add_argument("--config", default="{}")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--workers", type=int, help="Simulation lanes, default 2 isolated or 1 shared")
    p.add_argument("--ms", type=float, help="Default 250 for isolated adaptive or 215 otherwise")
    p.add_argument("--memory", type=float, default=0)
    p.add_argument("--full-precision", action="store_true")
    main(p.parse_args())
