# Public lookahead for Kata

[中文](SEARCH_CN.md) · [Validation notes](SEARCH_RESULTS.md) · [V4 packets](OBSERVER_ABI_4.md)

For automatic width and depth under a time limit, use [adaptive search](ADAPTIVE_SEARCH.md). The following guide covers fixed evaluation caps.

Start with 4 or 8 extra evaluations on CPU or 16 on CUDA. Try a 205 ms target on dedicated hardware and 150 ms on a shared device. Measure full games on the deployment machine. Check maximum latency and the number of completed evaluations or [calibrate the cap](#choose-an-evaluation-cap-on-the-deployment-machine).

## Install

Run from the project root on an x86-64-v3 processor with Python 3.10+. For an offline kit that already includes the weights and binaries, install the two dependencies and verify the files.

```sh
python -m pip install -r requirements-eval.txt
python scripts/fetch_search_weights.py --verify-only
python scripts/bench_search.py --device cpu --threads 4 --evals 8 --steps 1440
```

For a checkout without weights or libraries, install the same dependencies and run these steps before benchmarking. The downloader verifies five published files against their SHA-256 hashes and preserves mismatched local files for inspection.

```sh
python scripts/fetch_search_weights.py
python scripts/build_search.py -j 2
```

The isolated search library builds in `sim/build/` with g++ on Linux or a threaded MinGW-w64 g++ on Windows. The match library is required for the timing fixture, paired duels, replay verification and integration tests. Run `sh sim/build_capi_v2_linux.sh` on Linux. On Windows use the [published DLL](../README.md) or build it with PowerShell.

```powershell
powershell -ExecutionPolicy Bypass -File sim\build_capi_v2.ps1 -RebuildAll
```

## Integrate a seat

```python
import torch
from runtime.kata_search import SearchConfig, SearchEngine

torch.set_num_threads(4)  # Try 1 for GPU inference.
cfg = SearchConfig(evals=16, time_ms=205, ticks=35, replies=4)
with SearchEngine(cfg, device="cpu", sim_workers=1) as engine:
    seat = engine.new_seat(side=0, seed=123)
    try:
        for words, effects in public_packets():  # Supplied by your host
            slot, tile = seat.decide(words, effects)
            send_move(slot, tile)  # Supplied by your host
    finally:
        seat.close()
```

Load and warm up the engine before starting the clock. Reuse the engine across matches, with a separate seat for each live player. Call `seat.reset(side=1, seed=456)` before reusing a seat. Send one packet in order every five ticks starting at tick zero, including forced waits. A mid-game start or loss of synchronization disables the replica for the rest of that match.

* Pass public Schema 4.2 `uint32[3712]` words and `uint32[4,576,4]` effects with horizon 60 and idle mode 1. The interface rejects private fields.
* `decide` returns `(0,0)` to wait, `(1..4, y*18+x)` for a card and `(5..6, 0)` for an ability. The Wave-3 `seat.act(...)` adapter returns a zero-based option or `None`. Use only one of these methods per decision.
* A one-turn override such as `seat.decide(words, effects, evals=4, time_ms=120)` can lower either configured limit. Passing 0 evaluations still updates the public history. To raise the ceiling, construct an engine with higher limits before the match.
* Inspect `seat.last_evals` for the number of extra neural rows returned in time and `seat.reason` for the last phase or fallback.

## Resource controls

| Setting | Meaning |
|---|---|
| `evals` | Maximum neural rows beyond the root policy, from 0 to 4096. Values below two retain the root move. Forced waits, sampled waits and the release finisher can use zero rows. |
| `ticks` | First simulation horizon, by default 35 ticks including command latency. |
| `replies` | Upper bound on retained branches for a predicted opposing move after all eight cards have been revealed. Set 0 to disable. The default 16-row budget can cover 8 initial leaves, 4 reply policies and 4 post-reply values. |
| `time_ms` | Positive decision time target up to 250. The internal cutoff is `min(235, 0.97*time_ms)` milliseconds. |
| `sim_workers` | Independent simulator lanes per seat, from 1 to 8. Defaults to 1. Try 2 or 4 on a single game with spare cores. |
| `batch` | Number of games sharing inference. Use 1 for single play. With multiple games the worker coalesces requests and serves leaves in smaller chunks. |

An inference batch may contain multiple positions. Fixed-shape graph padding contributes no candidate scores. Simulation, legality checks and the root policy use time but do not count as additional evaluations. A kernel that runs past a deadline may finish in the background. The caller discards late outputs.

```sh
python scripts/bench_search.py --threads 4 --evals 8 --steps 1440 --out runs/cpu.json
python scripts/bench_search.py --threads 4 --evals 8 --steps 1440 --fast-bf16 --sim-workers 2 --out runs/fast.json
python scripts/bench_search.py --device cuda --threads 1 --evals 16 --steps 1440 --games 2 --out runs/gpu.json
```

`all_ms` measures the `act` call. `all_total_ms` also includes observation extraction and mask generation. Check `total_overruns` and `evaluations`. The benchmark exits with a failure status if any total reaches 250 ms. Initialization is separate. Leave extra margin on loaded hosts. Python cannot enforce a hard real-time guarantee when the OS suspends execution or the device stalls.

The CUDA default uses compensated BF16 on supported hardware and falls back to FP32 for older GPUs or PyTorch builds. `--fast-bf16` may change moves and is useful only with native BF16 support. Use `--eager` or `graph=False` if CUDA Graphs are unavailable.

For a deadline that starts before observation extraction, use `--budget-from-read`.
Deduct the time spent preparing the public packet as in this example. Pass
even a late packet to keep the history continuous.

```python
import time

start = time.perf_counter_ns()
words, effects, fault = battle.extract_obs_v4_public(side)
if fault:
    raise RuntimeError("Public observer fault")
remaining = max(0.001, cfg.time_ms - (time.perf_counter_ns() - start) / 1e6)
slot, tile = seat.decide(words, effects, time_ms=remaining)
```

## Optional process isolation for a single seat

If a model or driver can stall, the host can run its clock outside the worker.
Allocate one persistent process per seat, with one model pair each. Start it
before the match. Call this function from an importable script under
`if __name__ == "__main__":` so Python can spawn the worker.

```python
import time
from runtime.isolated_search import IsolatedSeat
from runtime.kata_search import SearchConfig

def play(battle, active, send_move):
    cfg = SearchConfig(evals=16, time_ms=150)
    with IsolatedSeat(cfg, device="cuda", threads=1, sim_workers=2) as seat:
        seat.reset(side=0, seed=123)
        while active():
            start = time.monotonic_ns()
            w, e, fault = battle.extract_obs_v4_public(0)
            if fault:
                raise RuntimeError("Public observer fault")
            send_move(*seat.decide(w, e, started_ns=start))
```

The host waits until `min(time_ms, 220)` ms from `started_ns`, or from the
call when omitted. Use `time.monotonic_ns()`. A host timeout returns `(0, 0)`
with reason `host_timeout`. Use each returned action exactly as given. The
worker commits only the acknowledged move at the next turn, discards stale
outputs and processes even late public packets in sequence. Host preemption
and time spent inside observation extraction can still exceed the limit.
Call `reset` between games and close the context after the last one.

Measure both seats with `python scripts/bench_search.py --isolated --device cuda --threads 1 --evals 16 --time-ms 150 --sim-workers 2 --steps 1440`.
The Wave-3 adapter uses shared inference without process isolation.

## Choose an evaluation cap on the deployment machine

Run each cap in a fresh process and keep the per-step records. Match the target
concurrency with `--games` and `--parallel`. Use a new output directory for every run.
The default measures one full game. Try at least two to capture more late-game
replies. Short opening samples can miss the most expensive decisions.

```sh
python scripts/tune_search.py --out runs/tune_cpu --threads 4 --caps 2 4 8 --games 2
python scripts/tune_search.py --out runs/tune_gpu --device cuda --threads 1 --sim-workers 2 --caps 8 16 32 --games 2 --time-ms 150
python scripts/tune_search.py --isolated --out runs/tune_isolated --threads 4 --sim-workers 2 --caps 2 4 8 --games 2 --time-ms 180
```

The default thresholds require a peak below 230 ms including the observation,
at least 12 attempts and at least 75% of attempts receiving the entire cap.
Adjust them with `--safety-ms`, `--min-searches` and `--min-fill`. The denominator
excludes forced and gated waits and includes searches that return zero rows.
Any root inference timeout, sampling timeout or lost synchronization disqualifies
the trial. The highest passing cap measures available compute. It does not
predict the strongest setting.

The tool writes `summary.json`. When `recommended_evals` is null, exit code 2
means no setting passed. Check `rejected`, try a longer run for small samples,
reduce concurrency or try smaller caps. Reuse a passing profile with the same
time accounting as `--budget-from-read`.

```python
import json
from pathlib import Path
import torch
from runtime.kata_search import SearchConfig, SearchEngine

profile = json.loads(Path("runs/tune_cpu/summary.json").read_text())
if profile["recommended_evals"] is None:
    raise RuntimeError("No tested configuration qualified")
torch.set_num_threads(profile["torch_threads"])
cfg = SearchConfig(**profile["config"])
engine = SearchEngine(cfg, **profile["engine"])  # Call engine.close() after use.
```

For a dedicated worker, calibrate with `--isolated` and `--parallel 1`. This
measures communication overhead. A single host timeout rejects the trial.
Read the corresponding profile and check `recommended_evals` as above. In
the single-seat loop use the following constructor in the guarded main function.

```python
cfg = SearchConfig(**profile["config"])
with IsolatedSeat(cfg, **profile["isolated_seat"]) as seat:
    seat.reset(side=0, seed=123)
    # Continue with the decision loop above
```

## Search algorithm

1. Use the v1.2.0 `enhanced_actor.npz` and `weights/decision.json` to choose when to deploy. Preserve the sampled action and the public finishing rule.
2. Shortlist legal options using the policy. Penalize nearby alternatives to cover distinct placements. Advance a separate C++ battle for each branch.
3. Score leaves with `actor_u008100.npz` and its matching `aux_heads_u008100.npz`. Only the first 51 value bins are used. The value branch precedes the dense policy head, so leaf evaluation can skip the tile head and dense EffectOracle. Rank open positions by `atanh(0.97*v)` plus option and placement priors. Use actual results for terminal branches.
4. Once all opposing cards have appeared, predict one legal response from an inferred cycle on the most promising lines. The default mixes the post-reply utility at 55%. Keep the first-round choice if the second round is incomplete, the sampled action when no useful leaves finish, or a wait when even the root policy misses its deadline.
5. Correct the replica using visible cards, the next draw, elixir, towers, units and the public event ledger. The replica uses a fixed synthetic seed. The host's per-seat seed drives policy sampling only. Unknown cards, pending orders, projectile paths, random spawns and hidden counters can cause discrepancies. The replica targets standard level 11 rules.

## Paired games and audit

```sh
python -m unittest discover -s tests -v
python scripts/kata_duel.py --device cpu --threads 4 --envs 1 --workers 1 --pairs 1 --search '{}' --timed --trace --out runs/example
python scripts/audit_search_replay.py runs/example
```

* Use a fresh output directory. `--timed` measures the deployed decision call after the public packet is available. The release opponent runs without a deadline. Omitting the flag allows all planned branches to complete for offline evaluation.
* Omitting `--search` gives the original sampler on both seats. For a one-ply search in Bash, use `--search '{"evals":8,"replies":0}'`. Both seats use the same root actor.
* Each pair fixes decks, shuffles and the seat RNG streams and swaps the policies. Confidence intervals resample whole pairs. Development, selection and test sets are partitions of the project's training inventory. The test split is held out for the search changes only.
* The audit replays logged actions with the referee, checking the public hand, elixir, towers, outcomes, paired schedule and timing summary. Each replica receives its own perspective only. Snapshot checks occur every 100 ticks and on plays or new reveals. `--limit 8` replays only the first eight games, while `full_run` summarizes the complete log.

## Portable export and Wave-3

```sh
python scripts/export_search_bot.py runs/portable --evals 16 --time-ms 205 --device cuda --batch 16
```

Keep the entire directory with `bot.py`. It pins the settings and verifies the hashes of the bundled runtime, weights and search binaries at import. Use `--target both` to include both platforms if both builds exist. For a single game use `--batch 1`. The full repository also provides [bt512/search_bot.py](../bt512/search_bot.py) with a fixed CUDA batch of 16 and a 16-row budget.

Prepare the [official Windows x64 environment](../bt512/README.md). In the benchmark directory use your local bot path.

```powershell
$bot = "D:\Kata\runs\portable\bot.py"
python benchmark.py smoke --bot $bot
python benchmark.py replay --bot $bot --out runs/search16
python benchmark.py score --bot $bot --out runs/search16
```

Keep the candidate, dependencies, weights and environment fixed throughout a run. Use a new output directory after any changes. A full BT512 rating requires 512 matches and the 1,760 calibration games. Head-to-head duels, slice estimates and timing tests measure different things.
