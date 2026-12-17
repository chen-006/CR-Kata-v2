# CR-Kata-v2 · Apex-18M

**Pure zero-sum self-play reinforcement learning for Clash Royale.**
A deterministic C++17 battle simulator with a public-information 16-channel EffectOracle, a
JAX training suite for Cloud TPU v5e-4, and dependency-light PyTorch inference.

[中文文档](README_CN.md) · [Architecture & training](docs/ARCHITECTURE_AND_TRAINING.md) ·
[Observer ABI (Schema 4.2)](docs/OBSERVER_ABI_4.md) · [Release v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0)

## Highlights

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

## Results (Wave-3, 128 games)

8 fixed opponents × 16 paired games each, pure network (no search), temperature
`STANDARD = (1.0, 0.5, 0.5)`. 0 faults, 0 timeouts, 0 illegal actions.

| checkpoint | Bradley–Terry | 95 % CI | W–D–L | score |
|---|---:|---|---:|---:|
| **u = 8100** (released) | **1975.45** | 1871.5 – 2073.6 | 108–0–20 | **84.4 %** |
| u = 8700 | 1943.88 | 1865.4 – 2057.4 | 105–0–23 | 82.0 % |

`u = 8100` beats every opponent head to head:

| opponent | W–L | opponent | W–L |
|---|---:|---|---:|
| buttercup | 14–2 | first_light_cr | 16–0 |
| royale_fish_b_v275 | 15–1 | cr_bench_moonlight | 16–0 |
| cr_bench_master_m169 | 16–0 | cr_rl_public_ppo_724m | 11–5 |
| kata_r3_102m_u2300 | 10–6 | golemsmash_latest | 10–6 |

The full record (per-opponent crowns, activity, hashes) is in
[weights/RESULTS_u8100.json](weights/RESULTS_u8100.json). Opponent bots are not part of this
repository.

## Repository layout

```
sim/        C++17 simulator, C ABI, Schema 4.2 observer, EffectOracle, build scripts,
            zero-copy Python VecEnv (crsim_vecenv_v2.py), game tables (CRTB)
train_v2/   frozen schema and shared contracts used by sim/ and train_cr/
train_cr/   JAX self-play trainer: model, critic, PPO/PPG, GAE, league, collector, checkpoints
runtime/    standalone PyTorch actor + single-battle binding (no JAX needed)
weights/    manifest and evaluation record; binaries come from the release
ops/        Cloud TPU v5e-4 launcher (all cloud identifiers are parameters)
scripts/    CPU launcher for tests and smoke runs, static isolation audit
docs/       architecture, observer ABI, interface contract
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

**2. Get the weights** (about 76 MiB; add `-p aux_heads_u008100.npz`, 689 KiB, for the value head):

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p actor_u008100.npz -p static_tab_v4.npy -p card_desc_v4.npy
# or
for f in actor_u008100.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f
done
```

**3. Verify.**

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu   # hashes + one forward pass
python -I -B runtime/crsim_v4_min.py --verify --device cpu       # 600-tick battle + 0-bit leakage check
```

With `weights/aux_heads_u008100.npz` present, `--verify` also prints the public value during the
game and checks that the value logits are bit-identical under the private-state perturbation.

**4. Play one seat.** From the repository root:

```python
from runtime.crsim_v4_min import ACTOR, HOG, BAIT, CrSimV4Engine, CrSimV4Battle
from runtime.apex18m_torch import Apex18MActor, init_seat_rng
bot, rng = Apex18MActor(ACTOR, device="cpu"), init_seat_rng(8100, 0)
with CrSimV4Engine(ACTOR) as e, CrSimV4Battle(e) as b:
    b.init_paired_deck(8100, e.deck_from_names(HOG), e.deck_from_names(BAIT))
    packed, oracle, fault = b.extract_obs_v4_public(0)
    if fault: raise RuntimeError(fault)
    slot, tile, rng = bot.sample_action(packed, oracle, rng_state=rng)
    if not b.submit_action(0, slot, tile)[0]: raise RuntimeError("action refused")
    b.step(5)
```

* Seats are 0 (blue) and 1 (red). Initialise the RNG once per seat per game and pass back the
  returned `rng`. Each decision: extract both observations, submit both actions, step 5 ticks
  (0.25 s). The full loop is in [`runtime/crsim_v4_min.py`](runtime/crsim_v4_min.py).
* `slot = 0` waits, 1–4 play a hand card, 5–6 use an ability. `tile = y * 18 + x` in the
  player's own perspective (red is already flipped).
* Decks are 8 distinct base card names spelled as in
  [`runtime/card_vocab_v4.json`](runtime/card_vocab_v4.json). Default card and king level 11.
* Inputs are `uint32[3712]` and `uint32[4, 576, 4]`; always check `fault`. Never give the policy
  the battle handle or the opponent's observation.

## Public value head

The actor was trained with an auxiliary value head on its own trunk. It reads exactly the same
public packet as the policy, so it is a fair real-time estimate of who is winning. Explained
variance on training batches at `u = 8100`: `actor_val_ev ≈ 0.87` (mean over u = 8051–8100; the
two-seat training critic reaches ≈ 0.95).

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

## Fairness and leakage

* The actor sees only its own seat's public packet and the public EffectOracle. Opponent hand,
  queue, elixir, RNG and pending commands are excluded by construction.
* `runtime/crsim_v4_min.py --verify` perturbs every private opponent field on cloned battles
  and asserts that both outputs are bit-identical, and so are the public value-head logits.
* `scripts/isolation_audit.py` statically checks that the trainer imports nothing but the
  standard library, NumPy, JAX and this repository.

## Release assets (v1.1.0)

| file | size | purpose |
|---|---:|---|
| `actor_u008100.npz` / `.json` | 75.3 MiB | inference actor and manifest (pinned SHA-256s) |
| `static_tab_v4.npy`, `card_desc_v4.npy` | 561 KiB | static card and entity tables for the actor |
| `aux_heads_u008100.npz` / `.json` | 689 KiB | public value head (+ belief and spatial heads), bound to the actor |
| `train_bundle_u008100.npz` / `.json` | 102.5 MiB | all trainable weights at u = 8100: actor + aux heads + critic |
| `train_opt_u008100.npz` / `.json` | 354.8 MiB | exact AdamW/PPG optimizer state at u = 8100 |
| `libcrsim_v2.dll` | 5.1 MiB | prebuilt Windows engine (built from this tree) |
| `CR-Kata-v2_Apex18M_u8100_BT1975_EvalKit.zip` | 71.8 MiB | self-contained evaluation kit (engine, runtime, weights, docs) |
| `SHA256SUMS.txt` | 1 KB | SHA-256 of every asset above |

Formats and digests: [weights/README.md](weights/README.md). v1.0.0 assets are unchanged and still
available.

## License and acknowledgements

* Code is released under the [MIT License](LICENSE), except the simulator in `sim/`, which is a
  port of crforge and stays under the Apache License 2.0
  (see [sim/NOTICE](sim/NOTICE) and [sim/LICENSE-APACHE-2.0](sim/LICENSE-APACHE-2.0)).
* Thanks to [voonhous/crforge](https://github.com/voonhous/crforge) for the reference simulator.

**Disclaimer.** Clash Royale is a game created and published by Supercell Oy. "Clash Royale",
"Supercell" and related names are trademarks of Supercell Oy. This is an independent,
non-commercial research project and is not affiliated with, endorsed by, or associated with
Supercell. It does not interact with the live game.
