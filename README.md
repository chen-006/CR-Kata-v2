# CR-Kata-v2 · Apex-18M

**Pure zero-sum self-play reinforcement learning for Clash Royale.**
A deterministic C++17 battle simulator with a public-information 16-channel EffectOracle, a
JAX training suite for Cloud TPU v5e-4, and dependency-light PyTorch inference.

[中文文档](README_CN.md) · [Architecture & training](docs/ARCHITECTURE_AND_TRAINING.md) ·
[Observer ABI (Schema 4.2)](docs/OBSERVER_ABI_4.md) · [Release v1.2.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.2.0) ·
[v1.1.0 training state](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0) ·
[CR-BT512 benchmark](bt512/README.md)

## Optional lookahead search

For a clock-controlled game, use [the adaptive bot](bt512/adaptive_bot.py).
Set `KATA_MS` to the decision budget in milliseconds (default 250).
It measures inference and simulation speed, widens the search when time permits,
and keeps the last completed choice if a deeper comparison runs late. A single
seat runs in a separate process by default. See the [setup, examples and measurements](docs/ADAPTIVE_SEARCH.md).

The [three-layer guide](docs/DEEP_SEARCH.md) covers 64 and 128 evaluation budgets,
full Apex search, compact tactical ranking, and timing on shared hardware.
The optional rankers use supervision from the released policy and public value predictions.

Follow the [search guide](docs/SEARCH.md) to install the engine, set an evaluation
budget and benchmark the decision deadline. The searcher maintains a separate
public board, compares simulated placements and can predict a reply once all
eight opposing cards have appeared. The published ratings below belong to the
original policies. See the [search validation notes](docs/SEARCH_RESULTS.md) for separate experiments.

## Highlights

* **v1.2.0: 512-game verified champion `gate_sharp`, BT 1989.96.** An FP64 checkpoint soup of
  eight exports of the run plus a calibrated public-information sampler (one forward pass per
  decision, 199-line `runtime/apex18m_decision.py`): 437/512 (85.35 %), +83.74 BT over the same
  weights with the release sampler (paired test p = 0.00097), and a net win against every one of
  the 8 opponents over 64 games each. A pure drop-in network `safe_crown` (`best_actor.npz`) is
  released as well.
* **Trained from scratch, terminal reward only.** +1 / −1 at the end of the game, no reward
  shaping, no human replays and no imitation. Paired games with side swap against a self-play
  league.
* **19.6 M-parameter actor (Apex-18M).** Entity transformer + Z2-equivariant board grid +
  planner, with one 7-way head `[WAIT, card0..3, ability0..1]` and a conditional 576-tile head.
* **Public-only EffectOracle.** For every hand card × 576 tiles the engine simulates 60 ticks
  (PhysGhost) of the visible board and reports 16 effect channels. Perturbing anything private to
  the opponent changes **0 bits** of what the agent sees.
* **Fast simulator.** C++17 port of [crforge](https://github.com/voonhous/crforge), multithreaded
  VecEnv with a zero-copy NumPy binding, built with `-Wall -Wextra -Werror`.
* **Cheap to train.** One spot TPU v5e-4, about 20 hours, about 800 M frames.
* **Open training state (v1.1.0).** The complete `u = 8100` learner is public: the actor with its
  public-information value head, the 6.96 M-parameter critic and the exact AdamW/PPG moments. Use
  the value head at inference, continue training from BT 1975.45, or train exploiters against it.

## Results

Wave-3 panel: 8 fixed opponents, paired games with side swap, card and king level 11, no search.
Every game was checked for 0 faults, 0 timeouts and 0 illegal actions. BT is Bradley–Terry with
Everlight (`first_light_cr`) fixed at 1500, fitted together with the same 1,760-game calibration;
the 95 % interval is a 200-sample bootstrap over side-swap clusters.

The panel has three slices: the **standard** 128 games (clusters 0–7, the slice earlier versions
reported and the one used during development), an independent **hold-out** of 256 games (clusters
8–23) and a further 128 games drawn **after** the candidates were frozen. In the **strict unseen-deck**
256 games neither side's deck appears in the standard slice. Each row is a separate fit; rows
overlap and must not be added or averaged.

| policy | games | score | BT | SE | 95 % CI |
|---|---|---:|---:|---:|---|
| **`gate_sharp`** (recommended) | all 512 | **437/512 · 85.35 %** | **1989.96** | 32.75 | 1923.4 – 2054.2 |
| `gate_sharp` | strict unseen decks 256 | 222/256 · 86.72 % | 2015.49 | 41.64 | 1935.4 – 2115.0 |
| `gate_sharp` | standard + hold-out 384 | 327/384 · 85.16 % | 1991.96 | 35.74 | 1923.2 – 2072.1 |
| `safe_crown` (pure network) | standard + hold-out 384 | 316/384 · 82.29 % | 1960.90 | 34.83 | 1890.4 – 2035.8 |
| `safe_crown` | standard 128 | 112/128 · 87.50 % | 2028.86 | 54.58 | 1923.2 – 2145.4 |
| eight-export soup, release sampler | all 512 | 404/512 · 78.91 % | 1906.22 | 30.27 | 1848.9 – 1968.6 |
| eight-export soup, release sampler | standard 128 | 111/128 · 86.72 % | 2017.93 | 53.66 | 1921.5 – 2145.2 |
| `u = 8100` (v1.1.0) | standard 128 | 108/128 · 84.38 % | 1975.45 | 51.05 | 1871.5 – 2073.6 |

`gate_sharp` over all 512 games (W–L, no draws):

| opponent | W–L | opponent | W–L |
|---|---:|---|---:|
| cr_bench_master_m169 | 64–0 | buttercup | 62–2 |
| first_light_cr | 60–4 | cr_bench_moonlight | 59–5 |
| royale_fish_b_v275 | 57–7 | cr_rl_public_ppo_724m | 50–14 |
| kata_r3_102m_u2300 | 44–20 | golemsmash_latest | 41–23 |

**Paired gains on the same games** against the eight-export soup with the release sampler (same
weights as `enhanced_actor.npz`):

| policy | games | net points | gain, 95 % paired CI | two-sided p | BT difference |
|---|---|---:|---|---:|---:|
| `gate_sharp` | all 512 | +33 | +6.45 pp [+2.93, +9.96] | 0.00097 | **+83.74** |
| `gate_sharp` | hold-out 256 | +22 | +8.59 pp [+3.91, +13.28] | 0.0015 | +116.32 |
| `gate_sharp` | strict unseen decks 256 | +20 | +7.81 pp [+3.12, +12.50] | 0.0033 | +111.72 |
| `safe_crown` | standard + hold-out 384 | +9 | +2.34 pp [−1.82, +6.51] | 0.34 | +40.52 (not significant) |

Read these numbers with their limits:

* `gate_sharp` loses 2 points to the plain soup on the standard 128 games and gains on all fresh
  games, so its gain is not an artefact of the development slice. `safe_crown` is the best pure
  network of this round on the panel, but its improvement over the soup is within noise, and it
  scores 21–27 against `golemsmash_latest` over 384 games.
* The standard 128 games flatter every policy: the soup's 2017.93 there becomes 1871.65 on the
  256-game hold-out. Compare models on the same games, not across slices.
* This is an offline, fixed, level-11 panel. Other decks, online time limits and stronger opponents
  can change the result. Timed opponents (e.g. the Master bot) can play differently on re-runs.

Per-game, per-cluster and paired records are in [weights/evidence/](weights/evidence/); the
`u = 8100` record is [weights/RESULTS_u8100.json](weights/RESULTS_u8100.json). Opponent bots are
not part of this repository.

## Repository layout

```
sim/        C++17 simulator, C ABI, Schema 4.2 observer, EffectOracle, build scripts,
            zero-copy Python VecEnv (crsim_vecenv_v2.py), game tables (CRTB)
train_v2/   frozen schema and shared contracts used by sim/ and train_cr/
train_cr/   JAX self-play trainer: model, critic, PPO/PPG, GAE, league, collector, checkpoints
runtime/    standalone PyTorch actor, gate_sharp public sampler, single-battle binding (no JAX)
weights/    manifests, decision.json and evaluation records; binaries come from the release
ops/        Cloud TPU v5e-4 launcher (all cloud identifiers are parameters)
scripts/    CPU launcher, static isolation audit, FP64 checkpoint soup (make_soup.py)
docs/       architecture, observer ABI, interface contract
bt512/      CR-BT512 benchmark: guide, fetch script, checksums, third-party notices
```

## Quick start (inference)

Requirements: 64-bit x86-64-v3 CPU (AVX2), Python 3.10+, `pip install -r requirements-eval.txt`.

**1. Get the engine.** Windows (MinGW-w64 g++):

```powershell
powershell -ExecutionPolicy Bypass -File sim\build_capi_v2.ps1 -RebuildAll
```

Linux (g++, binutils; use a build path without spaces):

```sh
sh sim/build_capi_v2_linux.sh
```

Or download the prebuilt `libcrsim_v2.dll` from the release into `sim/build/`.

**2. Get the weights** (v1.2.0, about 151 MiB for both networks):

```sh
gh release download v1.2.0 -R chen-006/CR-Kata-v2 -D weights \
   -p enhanced_actor.npz -p best_actor.npz -p static_tab_v4.npy -p card_desc_v4.npy
# or
for f in enhanced_actor.npz best_actor.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.2.0/$f
done
```

The JSON manifests and `weights/decision.json` are already in the repository. The v1.1.0
`actor_u008100.npz` and its value head still come from
[v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0) (see
[Public value head](#public-value-head)). Everything at once, engine included, is in
`CR-Kata-v2_Apex18M_v1.2.0_BT1990_EvalKit.zip`.

**3. Verify.**

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu --actor weights/enhanced_actor.npz
python -I -B runtime/crsim_v4_min.py --verify --device cpu --decision weights/decision.json  # gate_sharp
python -I -B runtime/crsim_v4_min.py --verify --device cpu --actor weights/best_actor.npz    # safe_crown
```

`--verify` plays 600 ticks (Hog vs. Log Bait), perturbs every private field of the opponent on a
cloned battle for each seat and requires the packet, the EffectOracle and the policy logits to be
bit-identical; with `--decision` the gate_sharp action must be identical as well. It refuses a
`decision.json` paired with any actor other than the one it pins. Without `--actor` and
`--decision` it checks `actor_u008100.npz` exactly as in v1.1.0.

**4. Play one seat with `gate_sharp`.** From the repository root:

```python
import json
from runtime.crsim_v4_min import HOG, BAIT, CrSimV4Engine, CrSimV4Battle
from runtime.apex18m_torch import Apex18MActor, init_seat_rng
from runtime.apex18m_decision import Settings, sample_action
meta = json.load(open("weights/decision.json"))
actor = "weights/" + meta["actor"]                       # enhanced_actor.npz, never best_actor.npz
bot, policy, rng = Apex18MActor(actor, device="cpu"), Settings(**meta["settings"]), init_seat_rng(8100, 0)
with CrSimV4Engine(actor) as e, CrSimV4Battle(e) as b:
    b.init_paired_deck(8100, e.deck_from_names(HOG), e.deck_from_names(BAIT))
    packed, oracle, fault = b.extract_obs_v4_public(0)
    if fault: raise RuntimeError(fault)
    slot, tile, rng = sample_action(bot, packed, oracle, rng, policy)
    if not b.submit_action(0, slot, tile)[0]: raise RuntimeError("action refused")
    b.step(5)
```

For the pure network use `bot = Apex18MActor("weights/best_actor.npz")` and
`slot, tile, rng = bot.sample_action(packed, oracle, rng_state=rng)` (release temperatures
`STANDARD = (1.0, 0.5, 0.5)`).

* Seats are 0 (blue) and 1 (red). Initialise the RNG once per seat per game and pass back the
  returned `rng`. Each decision: extract both observations, submit both actions, step 5 ticks
  (0.25 s). The full loop is in [`runtime/crsim_v4_min.py`](runtime/crsim_v4_min.py).
* `slot = 0` waits, 1–4 play a hand card, 5–6 use an ability. `tile = y * 18 + x` in the
  player's own perspective (red is already flipped).
* Decks are 8 distinct base card names spelled as in
  [`runtime/card_vocab_v4.json`](runtime/card_vocab_v4.json). Default card and king level 11.
* Inputs are `uint32[3712]` and `uint32[4, 576, 4]`; always check `fault`. Never give the policy
  the battle handle or the opponent's observation. `sample_action` of `apex18m_decision.py`
  rejects any packet with private fields filled or a different ghost configuration.

## How gate_sharp decides

`runtime/apex18m_decision.py` needs only NumPy and PyTorch and reads nothing but the seat's public
packet, the public EffectOracle and the actor's logits. Per decision:

1. **Play or wait.** With `L` the log-sum-exp of the legal non-wait logits minus the WAIT logit and
   `m` the own elixir, the log-odds of playing become `2.3 · (L + 1.8) − 1.8 + clip((m − 9.2) / 0.7, 0, 1)`:
   confident moments get sharper, hesitant ones get quieter, a nearly full elixir bar pushes play.
2. **Which card, where.** Conditional card temperature 0.28, placement temperature 0.20 for troops
   and buildings and 0.25 for spells. The network still sets every ordering.
3. **Public spell finish.** Near the end of regulation, in overtime, or against the king tower, a
   spell whose EffectOracle crown-damage prediction covers the target tower's remaining HP (also
   counting damage already in flight and two affordable spells in overtime) is cast directly.
   The prediction is quantised to 500/32 HP, so it is a forecast, not a guaranteed kill.

All of this is the `Settings` in [`weights/decision.json`](weights/decision.json) (canonical code
`z5gBM_wAAHAAUABkAAABkAAAAAADIAA`). Each seat keeps its own SplitMix64 stream that advances once
per decision. Mean time per decision with a legal play: 9.71 ms on an RTX 4060 Laptop GPU.

## Public value head

The actor was trained with an auxiliary value head on its own trunk. It reads exactly the same
public packet as the policy, so it is a fair real-time estimate of who is winning. It belongs to the
v1.1.0 actor `u = 8100` (BT 1975.45) and is not part of `enhanced_actor.npz` or `best_actor.npz`:

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights -p actor_u008100.npz -p aux_heads_u008100.npz
```

Explained variance on training batches at `u = 8100`: `actor_val_ev ≈ 0.87` (mean over
u = 8051–8100; the two-seat training critic reaches ≈ 0.95).

```python
from runtime.apex18m_torch import Apex18MActor
bot = Apex18MActor("weights/actor_u008100.npz", aux_heads="weights/aux_heads_u008100.npz", device="cpu")
# or: bot = Apex18MActor("weights/train_bundle_u008100.npz")  # the bundle carries the head itself
value, win_prob, logits = bot.predict_value(packed, oracle)   # one seat's packet(s), batched or not
print(f"value {value[0]:+.3f}  expected score {win_prob[0]:.1%}")
```

* `value ∈ [−1, 1]` is the expected discounted terminal reward from that seat's point of view
  (+1 win, −1 loss, 0 draw); `win_prob = (value + 1) / 2` is the matching expected score.
* `logits` are the 51 HL-Gauss logits over `arange(-25, 26) * 0.06`; `value =
  clip(Σ softmax(logits) · centers, −1, 1)`, exactly as in `train_cr/ppo.py` and `train_cr/gae.py`.
* `forward_batch(packed, oracle, return_value=True)` returns the policy logits and the raw
  `aux_val [B, 54]` from one forward pass. Columns 51–53 are a terminal-only win/draw/loss
  auxiliary, not a mid-game estimate.
* JAX training code and this PyTorch runtime agree to `7.6e-6` on the 54 logits and `5.1e-7` on
  `value` (24 real mid-game observations).

## Training (`train_cr/`)

Install `pip install -r requirements-train.txt` (on a TPU VM use `jax[tpu]==0.6.2`).

**CPU tests and smoke run** (4 emulated devices, no GPU, about 5–10 min for the whole suite on 4 cores):

```sh
python scripts/cpu_launch.py -- -m unittest discover -s train_cr/tests -t . -v
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/smoke --profile cpu_smoke \
    --cpu-test --warmup-wait --ticks 4 --macro-ticks 2 --updates 2
```

The suite covers the mana prior and evaluation temperature, 0-ULP Z2 mirror equivariance of the
actor, critic antisymmetry, joint PPO and terminal GAE, an XLA HLO audit of the six production
TPU kernels, a 4-device end-to-end train → bit-identical resume → verify, PPO/critic rollback on
NaN and KL spikes, a full-size 19.6 M train + sealed export, train-bundle warm start with
optimizer restore and resume, and JAX ↔ PyTorch parity of the public value head.

**Cloud TPU v5e-4.** All identifiers come from environment variables or flags; nothing is
hard-coded and no proxy is injected.

```sh
export CR_GCP_PROJECT=your-project CR_TPU_ZONE=us-west4-a CR_GCS_BUCKET=gs://YOUR_BUCKET
python ops/tpu_launch.py check                 # offline: audit + source bundle
python ops/tpu_launch.py create                # spot v5litepod-4
python ops/tpu_launch.py sync --bootstrap      # upload, build libcrsim_v2.so, install JAX
# Stage 1
python ops/tpu_launch.py start --run-id apex18m -- --deck-pool core80 --workers 52 \
    --checkpoint-every 100 --export-every 300 --updates 3000
# Stage 2 (resume)
python ops/tpu_launch.py start --run-id apex18m -- --resume --deck-pool mixed900 \
    --sharp-frac 0.35 --adaptive-decks --workers 52 --checkpoint-every 100 --export-every 300
# Plateau step-downs (resume): --lr-scale 0.5 --macro-ticks 32, later --lr-scale 0.25 --macro-ticks 64
python ops/tpu_launch.py status --run-id apex18m
python ops/tpu_launch.py delete
```

See [docs/ARCHITECTURE_AND_TRAINING.md](docs/ARCHITECTURE_AND_TRAINING.md) for the schedule
and why the step-downs matter.

### Continue training from u = 8100 (BT 1975.45)

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p train_bundle_u008100.npz -p train_opt_u008100.npz     # 102.5 MiB + 354.8 MiB
```

* `--init-from weights/train_bundle_u008100.npz` loads the actor (98 policy tensors + 3 auxiliary
  heads) and the critic, keeps `update = 8100` and `frames = 796,262,400` so the LR, prior and
  tile-entropy schedule continue where they were, and registers the bundle policy as a pinned
  anchor in the league. `--init-reset-clock` starts a fresh schedule at update 0 instead.
* `--init-opt weights/train_opt_u008100.npz` also restores the exact AdamW/PPG moments, so the
  optimizer counters continue from `[61176, 122408, 7648]` (actor, critic, PPG) with no Adam
  re-warm-up. Without it the moments start at zero.
* `--init-pool-actor ACTOR.npz` (repeatable) adds more `cr_clean_7way_v1` actors as initial league
  opponents. The original run's 42-snapshot league and its replay buffer are not part of the
  release, so a continued run starts with the bundle policy as its only anchor and an empty replay.
* After the first checkpoint the run is an ordinary run: restart it with `--resume` (no
  `--init-*` flags).

Local 4-device CPU smoke test of the real bundle (about 75 s per update on 4 cores, no GPU):

```sh
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/u8100_smoke --profile apex_18m_7way \
    --cpu-test --cpu-serial --warmup-wait --envs-per-chip 4 --ticks 4 --macro-ticks 2 \
    --updates 2 --init-from weights/train_bundle_u008100.npz --init-opt weights/train_opt_u008100.npz
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/u8100_smoke --profile apex_18m_7way \
    --cpu-test --cpu-serial --warmup-wait --envs-per-chip 4 --ticks 4 --macro-ticks 2 \
    --updates 1 --resume
```

Cloud TPU v5e-4, with the flags the run used at `u = 8100` (recorded in
`weights/train_bundle_u008100.json` → `source_config`):

```sh
gcloud compute tpus tpu-vm ssh cr-kata-v2 --zone "$CR_TPU_ZONE" --project "$CR_GCP_PROJECT" --command \
  'mkdir -p ~/cr/init && cd ~/cr/init && for f in train_bundle_u008100 train_opt_u008100; do
     for e in npz json; do curl -fsSLO https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f.$e; done
   done'
# the quotes keep ~ for the TPU VM (train_cr.run expands it there)
python ops/tpu_launch.py start --run-id apex18m_u8100 -- \
    --init-from '~/cr/init/train_bundle_u008100.npz' --init-opt '~/cr/init/train_opt_u008100.npz' \
    --deck-pool mixed900 --sharp-frac 0.5 --adaptive-decks --lr-scale 0.5 --macro-ticks 32 \
    --workers 52 --checkpoint-every 100 --export-every 300
# after a spot preemption: same run id, --resume and the same training flags, no --init-*
```

**Exploiter training against u = 8100.** `--exploiter-from-bundle` warm-starts from the bundle and
keeps every opponent frozen at the bundle policy (plus any `--init-pool-actor`), so the learner
specialises in beating it. Export it periodically and feed the result back into a main run with
`--inject-exploiter`.

```sh
python ops/tpu_launch.py start --run-id exploit_u8100 -- \
    --init-from '~/cr/init/train_bundle_u008100.npz' --exploiter-from-bundle \
    --deck-pool mixed900 --workers 52 --checkpoint-every 100 --export-every 100 --updates 1000
```

`--init-from` cannot be combined with `--resume`, `--exploiter-target` or
`--exploiter-from-ckpt`; `--init-opt`, `--init-reset-clock` and `--exploiter-from-bundle` require
`--init-from`.

### Checkpoint soup

`scripts/make_soup.py` averages compatible `cr_clean_7way_v1` actors in FP64 (optionally
weighted) and exports a verified actor with `train_cr.export.export_actor`. Averaging the eight
exports `u = 7500, 8100, 8400, 8700, 9000, 9600, 9900, 10144` of the released run with equal
weights reproduces `enhanced_actor.npz` byte for byte (`npz_sha256 481a3f3a…6adfb64`):

```sh
python -I -B scripts/make_soup.py --out runs/soup/actor_soup.npz --update 99002 \
    actor_u007500.npz actor_u008100.npz actor_u008400.npz actor_u008700.npz \
    actor_u009000.npz actor_u009600.npz actor_u009900.npz actor_u010144.npz
```

Only `actor_u008100` of these exports is published. Averaging only makes sense for checkpoints of
one run. Details in [docs/ARCHITECTURE_AND_TRAINING.md](docs/ARCHITECTURE_AND_TRAINING.md#9-v120-checkpoint-soup-and-public-decision-calibration).

## Fairness and leakage

* The actor sees only its own seat's public packet and the public EffectOracle. Opponent hand,
  queue, elixir, RNG and pending commands are excluded by construction.
* `runtime/crsim_v4_min.py --verify` perturbs every private opponent field on cloned battles
  and asserts that both outputs are bit-identical, and so are the policy logits, the public
  value-head logits and, with `--decision`, the gate_sharp action.
* `gate_sharp` adds no search and no opponent model: one forward pass and public arithmetic per
  decision. The v1.2.0 evaluation additionally checked 112 sampled states per policy on both
  seats (0 differing packet bits, logit bits and actions; `weights/evidence/privacy_latency.json`).
* `scripts/isolation_audit.py` statically checks that the trainer imports nothing but the
  standard library, NumPy, JAX and this repository.

## Benchmark your own bot: CR-BT512 Wave-3 v1

The 512-game evaluation behind the v1.2.0 result is published as a frozen, self-contained
package (engine, eight examiners, 1,760-game calibration pool, raw logs; 993 MiB) in release
[`bt512-wave3-v1`](https://github.com/chen-006/CR-Kata-v2/releases/tag/bt512-wave3-v1).
`benchmark.py check` re-scores the archived games on CPU in seconds (BT512 1989.96, 437/512);
`replay --bot my_bot.py` plays all 512 games for any Python bot. Setup, bot interface, fixed rules,
checksums and third-party licenses (including **Buttercup by B)**): [bt512/README.md](bt512/README.md).

## Release assets (v1.2.0)

| file | size | purpose |
|---|---:|---|
| `enhanced_actor.npz` / `.json` | 75.3 MiB | `gate_sharp` network: FP64 soup of 8 exports (u = 7500 … 10144) |
| `decision.json` | 436 B | `gate_sharp` sampler settings, bound to `enhanced_actor.npz` by SHA-256 |
| `best_actor.npz` / `.json` | 75.3 MiB | `safe_crown` pure network for the unmodified release sampler |
| `static_tab_v4.npy`, `card_desc_v4.npy` | 561 KiB | static card and entity tables for the actor |
| `libcrsim_v2.dll` | 5.1 MiB | prebuilt Windows engine (built from this tree, same as v1.1.0) |
| `CR-Kata-v2_Apex18M_v1.2.0_BT1990_EvalKit.zip` | 141.2 MiB | self-contained evaluation kit (engine, runtime, both networks, evidence, docs) |
| `SHA256SUMS.txt` | 1 KB | SHA-256 of every asset above |

The resumable `u = 8100` training state and its public value head stay in
[v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0) (`actor_u008100`,
`aux_heads_u008100`, `train_bundle_u008100`, `train_opt_u008100`). The value head is bound to
`actor_u008100.npz` only; do not pair it with `enhanced_actor.npz` or `best_actor.npz`.
Formats and digests: [weights/README.md](weights/README.md). v1.0.0 and v1.1.0 assets are unchanged.

## License and acknowledgements

* Code is released under the [MIT License](LICENSE), except the simulator in `sim/`, which is a
  port of crforge and stays under the Apache License 2.0
  (see [sim/NOTICE](sim/NOTICE) and [sim/LICENSE-APACHE-2.0](sim/LICENSE-APACHE-2.0)).
* The CR-BT512 package redistributes third-party examiner bots under their own licenses, listed in
  [bt512/THIRD_PARTY_NOTICES.md](bt512/THIRD_PARTY_NOTICES.md). It uses **Buttercup by B)** as an examiner.
* Thanks to [voonhous/crforge](https://github.com/voonhous/crforge) for the reference simulator.

**Disclaimer.** Clash Royale is a game created and published by Supercell Oy. "Clash Royale",
"Supercell" and related names are trademarks of Supercell Oy. This is an independent,
non-commercial research project and is not affiliated with, endorsed by, or associated with
Supercell. It does not interact with the live game.
