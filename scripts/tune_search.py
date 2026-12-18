"""Find a sustainable evaluation cap with the real end-to-end match benchmark.

Run one warm engine per setting in an isolated process. The recommendation is
a throughput measurement on this machine, not a ranking of playing strength.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


BENCHMARK = Path(__file__).with_name("bench_search.py").resolve()


def assess(run, *, safety_ms=20., min_searches=12, min_fill=.75):
    """Count zero-result attempts too. Forced waits must not inflate coverage."""
    if not 0 <= safety_ms < 250 or min_searches < 1 or not 0 < min_fill <= 1:
        raise ValueError("Invalid calibration thresholds")
    cfg, rows = run["config"], run["decisions"]
    n = cfg["evals"]
    if n < 2 or not cfg["budget_from_read"] or not rows or len(rows) != run["summary"]["calls"]:
        raise ValueError("Expected a complete measurement with --budget-from-read and evals >= 2")
    if any(not (0 <= r["evaluations"] <= n and 0 <= r["ms"] <= r["total_ms"] < float("inf"))
           for r in rows):
        raise ValueError("Invalid time or evaluation count")
    peak = max(r["total_ms"] for r in rows)
    attempts = [r for r in rows if r["reason"] not in ("forced", "gate")]
    completed = sum(r["evaluations"] == n for r in attempts)
    fill = completed / max(1, len(attempts))
    misses = sum(r["reason"] in ("actor_timeout", "sampler_timeout", "host_timeout", "desync") for r in rows)
    rejected = []
    if peak >= 250 - safety_ms:
        rejected.append("peak")
    if misses:
        rejected.append("root_fallback")
    if len(attempts) < min_searches:
        rejected.append("too_few_searches")
    if fill < min_fill:
        rejected.append("partial_searches")
    return dict(evals=n, calls=len(rows), searches=len(attempts), full=completed,
                fill=round(fill, 5), root_fallbacks=misses, peak_ms=round(peak, 4),
                overruns=sum(r["total_ms"] >= 250 for r in rows), rejected=rejected)


def recommend(trials):
    return max((t["evals"] for t in trials if not t["rejected"]), default=None)


def tune(args):
    if args.isolated and args.parallel != 1:
        raise ValueError("Use --parallel 1 with --isolated")
    if (not 0 <= args.safety_ms < 250 or not 0 < args.min_fill <= 1 or
            not 0 < args.time_ms <= 250 or not 1 <= args.sim_workers <= 8 or
            min(args.games, args.parallel, args.steps, args.threads, args.min_searches) < 1 or
            not all(2 <= n <= 4096 for n in args.caps)):
        raise ValueError("Check caps (2..4096), worker counts, time budget and thresholds")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.steps < 1440:
        print("Short timing window. Confirm the selected cap with --steps 1440 to cover late replies.",
              file=sys.stderr, flush=True)
    flags = (["--fast-bf16"] if args.fast_bf16 else []) + (["--eager"] if args.eager else [])
    if args.isolated:
        flags.append("--isolated")
    trials = []
    for n in sorted(set(args.caps)):
        raw = args.out / f"evals_{n}.json"
        cmd = [sys.executable, str(BENCHMARK), "--budget-from-read", "--out", str(raw),
               "--device", args.device, "--threads", str(args.threads), "--evals", str(n),
               "--sim-workers", str(args.sim_workers), "--steps", str(args.steps),
               "--time-ms", str(args.time_ms), "--games", str(args.games),
               "--parallel", str(args.parallel), *flags]
        code = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        # bench_search writes all data, then exits 1 on a 250 ms overrun.
        if code not in (0, 1) or not raw.is_file():
            raise subprocess.CalledProcessError(code, cmd)
        run = json.loads(raw.read_bytes())
        trial = assess(run, safety_ms=args.safety_ms, min_searches=args.min_searches, min_fill=args.min_fill)
        if (trial["evals"] != n or code != int(trial["overruns"] > 0) or
                run["config"].get("isolated", False) != args.isolated):
            raise RuntimeError(f"Inconsistent benchmark output for {raw}")
        trials.append(trial)
        print(json.dumps(trial), flush=True)
    cap = recommend(trials)
    report = dict(options=vars(args), trials=trials, recommended_evals=cap)
    if cap is not None:
        report["config"] = dict(evals=cap, time_ms=args.time_ms)
        options = dict(device=args.device, sim_workers=args.sim_workers,
                       graph=not args.eager, fast_bf16=args.fast_bf16)
        if args.isolated:
            report["isolated_seat"] = dict(options, threads=args.threads)
        else:
            report["engine"] = dict(options, batch=min(args.games, args.parallel))
        report["torch_threads"] = args.threads
    (args.out / "summary.json").write_text(json.dumps(report, default=str, indent=2)+"\n", encoding="utf-8")
    if cap is None:
        print("No cap qualified. Inspect rejected reasons and retry with a new output folder.")
        return 2
    print(f"Recommended evals={cap} at time_ms={args.time_ms}. Keep the tested engine and thread settings.")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New directory for raw measurements and summary")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--sim-workers", type=int, default=1)
    p.add_argument("--caps", nargs="+", type=int, default=[4, 8, 16])
    p.add_argument("--steps", type=int, default=1440,
                   help="Maximum five-tick decisions per seat per game (default: full match)")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--isolated", action="store_true",
                   help="Calibrate IsolatedSeat including its host deadline and IPC costs")
    p.add_argument("--time-ms", type=float, default=180.)
    p.add_argument("--safety-ms", type=float, default=20., help="Required margin below 250 ms")
    p.add_argument("--min-fill", type=float, default=.75, help="Required fraction of full searches")
    p.add_argument("--min-searches", type=int, default=12)
    p.add_argument("--fast-bf16", action="store_true")
    p.add_argument("--eager", action="store_true")
    raise SystemExit(tune(p.parse_args()))


if __name__ == "__main__":
    main()
