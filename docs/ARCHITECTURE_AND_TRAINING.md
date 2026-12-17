# Architecture and training

This note summarises how the released **Apex-18M** actor (`u=8100`, BT 1975.45) was built and
trained. Wire formats are specified in [OBSERVER_ABI_4.md](OBSERVER_ABI_4.md) (Schema 4.2, the
normative contract); [V4_INTERFACE_CONTRACT_V41.md](V4_INTERFACE_CONTRACT_V41.md) is kept for
history and for its channel list in section 4.2.

## 1. Simulator (`sim/`)

* **Engine.** A deterministic C++17 port of [crforge](https://github.com/voonhous/crforge)
  (commit `c82e2d0f`) for game data version `17.456.261210`. Ported functions name the crforge file
  they were read from. Builds with `-std=c++17 -O3 -march=x86-64-v3 -Wall -Wextra -Werror
  -ffp-contract=off`, so results are bit-identical across MinGW-w64 and Linux g++.
* **Game tables.** `sim/build/tables_17.456.261210.bin` (CRTB v1, 1.42 MiB,
  SHA-256 `9bfbf96d…608d`). The engine, the Python schema (`train_v2/schema_v2.py`) and the actor
  manifest all pin this digest.
* **C ABI.** `sim/include/crsim/sim_capi_v2.h`: 46 exported `crsim_v2_*` functions (39 legacy +
  7 Schema 4.2), a multi-threaded VecEnv with double-buffered `step_async` / `wait_step`, paired
  deck initialisation with side swap, active-only battle cloning and single-seat public extraction.
* **Schema 4.2 observation.** One seat sees a `uint32[3712]` packet: global/economy words, 48
  entity slots, 24 decision tokens, 16 recent public events, auxiliary coordinates, legal masks
  for 4 hand slots × 576 tiles and the hand/queue the player is allowed to know.
* **EffectOracle (16 channels).** For every hand card and every one of the 576 tiles the engine
  packs 16 signed bytes (`uint32[4, 576, 4]`, value = byte / 32) describing the predicted effect
  of playing that card there: damage and kills on visible units and towers, spell value, tower
  threat, placement safety and so on. It is computed **only from public state** — visible units,
  public card levels and the acting player's own hand.
* **PhysGhost (H = 60 ticks).** Each oracle query clones the visible part of the battle into a
  ghost world, idles the opponent (`ghost_idle_mode=1`) and runs 60 ticks (3 s) of real physics.
  The opponent's hand, queue, elixir, RNG and pending commands never enter the ghost.
* **Zero-bit leakage check.** `runtime/crsim_v4_min.py --verify` clones the battle per seat,
  perturbs everything private to the opponent, and asserts that both the packet and the
  EffectOracle are bit-identical before and after.

## 2. Actor: Apex-18M (`train_cr/model.py`)

19,590,225 deployed parameters (`apex_18m_7way`, 98 tensors, BF16 activations on TPU).

* **Entity stream.** 48 entity slots + 24 decision tokens + 16 recent events, embedded with the
  frozen static card/entity tables (`static_tab_v4`, `card_desc_v4`), 3 transformer layers
  (`d=512`, 4 heads, FF 1024).
* **Grid stream.** A 32 × 18 board at 256 channels with ConvNeXt-style blocks and a
  fine depth-wise **Z2-symmetric** kernel: mirroring the board left↔right mirrors the policy
  exactly (0-ULP test in `train_cr/tests`), including the `18 − x` mapping of even-footprint
  buildings.
* **Entity ↔ grid coupling.** Entity features are splatted onto the board through Z2-paired
  lanes (current position and the position 20 ticks ahead), so attention and convolution
  share one spatial picture.
* **Planner.** 2 layers (`d=512`, 4 heads, FF 1280) over the fused tokens, plus 20 public economy
  features and a 4-value per-card tile-quality summary taken from the EffectOracle.
* **7-way joint head.** One categorical over `[WAIT, card0..3, ability0..1]` and a conditional
  576-way tile head for the chosen card. The tile head reads the 16 EffectOracle channels of that
  card directly.
* **Evaluation temperature.** `STANDARD = (1.0, 0.5, 0.5)` keeps the raw `P(WAIT)` and only
  sharpens the conditional card and tile distributions. Dividing all seven logits by 0.5 would
  change the wait rate.

## 3. Critic: Crit-Z2-DualLane-Fast (`train_cr/critic.py`)

6,956,800 parameters, used only in training (the exported actor contains 0 critic and 0
auxiliary parameters; since v1.1.0 the critic and the auxiliary heads are released separately,
see section 8). It sees **both** seats' public packets (80 tokens, `d=256`, 2 layers) and is
antisymmetric by construction: swapping the seats negates the value, matching the zero-sum
game. Distributional value heads predict the terminal outcome.

## 4. Learning algorithm (`train_cr/ppo.py`, `gae.py`, `learner.py`)

* **Reward.** 100 % terminal zero-sum: +1 win, −1 loss, 0 draw. No shaping
  (`GAMMA=0.9998`, `LAMBDA=0.99`, PBRS = 0).
* **Joint PPO with one denominator.**
  `ratio = exp((logp_act − old_act) + is_card · (logp_tile − old_tile))`, so the card and its tile are one
  action. Tile entropy and z-loss terms are scaled by the chain-rule weight `π(card|s)` so that
  they do not overpower the policy gradient on a head that is only active ~4 % of the time.
* **Mana prior.** One convex forward-KL reference prior over the 7-way head, a function of free
  elixir (bounded gradient `π − q ∈ [−1, 1]`), annealed out over training. It removes the classic
  "spam every card" and "sit at 10 elixir" failure modes without reward shaping.
* **PPG phase.** Periodic auxiliary phase that distils value and world-model targets (opponent
  elixir, opponent hand, HP deltas, spatial occupancy) into the actor trunk under a KL anchor.
* **Critic.** One epoch per update plus a 5 % `TerminalReplay` of recent terminal frames.
* **Rollback guards.** Any non-finite value or KL spike rejects the update and keeps the weights
  bit-exact (tested in `test_07_rollback_kl_and_nan`).
* **Determinism.** Checkpoints are atomic and content-addressed; two resumes from the same
  checkpoint produce bit-identical weights (`test_06`).

## 5. Self-play league (`train_cr/league.py`, `decks_v2.py`)

Every environment is a **paired game with side swap**: the same seed is played twice with the
decks exchanged, which cancels most deck and side luck.

* **Stage 1 (`u = 0 … 3027`).** `core80` deck pool (8 archetypes × 10 decks covering 108 cards).
  50 % pure self-play, 50 % PFSP against a 32-slot history pool.
* **Stage 2 (`u ≥ 3028`).** Tiered **40 + 8** pool: 40 history snapshots (PFSP weight
  `(1 − wr)^2.5`, decayed statistics) plus up to 8 milestone anchors kept every 600 updates, and a
  separate non-evictable exploiter tier with a 25 % sampling floor.
  `mixed900` decks: 30 % `core80`, 60 % the 900-deck `full900` corpus, 10 % role-preserving
  one-card mutations. 35 % of frozen opponents play with sharpened temperatures, and half of the
  games are steered towards the learner's weakest archetype match-ups.

## 6. Breaking the plateau

Wave-3 BT (128 games, 8 fixed opponents, 16 games each):

| update | frames | BT | note |
|---:|---:|---:|---|
| 300 | 29 M | 1033 | first export, pure self-play from scratch |
| 900 | 88 M | 1421 | |
| 3300 | 324 M | 1590 | first Stage 2 checkpoint |
| 6900 | ~680 M | 1706 | plateau around ~1730 for 900 updates |
| **8100** | ~795 M | **1975** | after the first LR step-down |
| 8700 | ~855 M | 1944 | second step-down, within one SE of u=8100 |

The plateau at ~1730 BT was diagnosed with per-term gradient decomposition probes: the
regularisers were clean, the cause was **AdamW noise**. The learning rate was still at its 1.5e-4
plateau (the cosine anneal only starts after 20 % of the 6 B-frame budget), and with
`macro_ticks = 16` every update was split into 8 optimizer steps of ~9 finished games each. Once
the policy stopped making gross mistakes, the remaining signal was smaller than the per-step
noise that Adam normalises to full step size.

The fix was a KataGo/AlphaZero-style **step schedule**, without shortening the anneal:

1. `--lr-scale 0.5 --macro-ticks 32` (lr 7.5e-5, 4 optimizer steps per update, ~2× games per
   step): **1730 → 1975 BT** within ~1,100 updates.
2. `--lr-scale 0.25 --macro-ticks 64 --sharp-frac 0.65` (lr 3.75e-5): reached 1944 BT at u=8700,
   within one standard error of u=8100.

The whole run used a single spot **Cloud TPU v5e-4** (about 13,000 learner seat-decisions per second
end-to-end, 7.4 GiB HBM) for roughly 20 hours from scratch. Simulator throughput is
the bottleneck the double-bank asynchronous pipeline in `train_cr/collect.py` is built around.

## 7. Fairness

* The actor receives only the Schema 4.2 public packet and the public EffectOracle of its own
  seat. The opponent's hand, queue, elixir, RNG and commands are not visible.
* The 0-bit leakage check runs on real battles, not synthetic inputs.
* Wave-3 evaluation: 128 games, 0 faults, 0 timeouts, 0 illegal actions; every action is validated
  by the engine and refused actions are counted.
* No search, no opponent model at inference: one forward pass per decision (every 5 ticks). The
  v1.2.0 `gate_sharp` sampler keeps this: it only recalibrates the actor's own distributions and
  reads public spell-damage predictions (section 9).

## 8. Released training state (v1.1.0)

The `u = 8100` checkpoint of the released run was decoded read-only and split into three
self-verifying archives (formats in [weights/README.md](../weights/README.md), code in
`train_cr/bundle.py`). The policy tensors are bit-identical to `actor_u008100.npz`.

| archive | content |
|---|---|
| `aux_heads_u008100` | `4_heads/aux_val [512, 54]`, `4_heads/aux_belief [512, 288]`, `2_grid/aux_spatial_half [256, 4]` (176,128 parameters) |
| `train_bundle_u008100` | actor 101 tensors (19,590,225 + 176,128), critic 33 tensors (6,956,800), `STATIC_TAB` |
| `train_opt_u008100` | AdamW `(m, v, t)` for the PPO actor step, the PPG phase and the critic |

**Learner state at u = 8100.** `frames = 796,262,400`, optimizer steps actor 61,176 /
critic 122,408 / PPG 7,648, 8 PPO rollbacks in the whole run (0 PPG, 0 critic, 0 non-finite).
Schedule: stage 1 of the frame schedule (< 800 M frames), `lr = 1.5e-4 × lr_scale 0.5 = 7.5e-5`,
`beta_prior = 0.00161`, `beta_tile = 0.00173`. Run flags: `mixed900`, `sharp_frac 0.5`,
adaptive decks, `macro_ticks 32`, 128 envs per chip, 52 workers, BF16. There is no PopArt or
other return normaliser: the critic and the value head predict HL-Gauss distributions over a
fixed support. Not released: the 42-snapshot league, the 32,768-frame terminal replay and the
RNG/collector clocks (a continued run re-seeds them from `--seed`).

**Public value head.** `aux_val = z_dec[:, 0] @ W` with `W = 4_heads/aux_val`, where `z_dec[:, 0]`
is the planner's final token 0 (the same token that feeds the WAIT head). Columns 0–50 are trained
with a cross-entropy to an HL-Gauss target (`σ = 0.045`, centers `arange(-25, 26) * 0.06`) of the
discounted terminal return, weight 0.08 in the PPO loss and 1.0 in the PPG phase; columns 51–53
get a loss/draw/win cross-entropy on terminal frames only (weight 0.25 in PPG). Decoding:
`value = clip(Σ softmax(aux_val[:, :51]) · centers, −1, 1)`, `win_prob = (value + 1) / 2`.
Training-batch explained variance around u = 8100: `actor_val_ev ≈ 0.87` (critic ≈ 0.95).

**Continuing.** `train_cr.run --init-from BUNDLE [--init-opt OPT]` rebuilds the learner from the
archives, keeps `update`/`frames` (or resets them with `--init-reset-clock`), pins the bundle
policy as a league anchor and then behaves like any other run: checkpoints, `--resume`,
`--export`, GCS replicas. Measured on the real archives with the 4-device CPU fixture: two
updates from the bundle (`u = 8100 → 8102`, with a PPG phase), a checkpoint, `--resume` to
`u = 8103` and `--verify`, all with 0 faults and 0 rollbacks; with `--init-opt` one update
moved the optimizer counters from `[61176, 122408, 7648]` to `[61178, 122412, 7650]`.

## 9. v1.2.0: checkpoint soup and public decision calibration

v1.2.0 adds no PPO update. It combines the exports of the released run and changes how actions
are drawn from the network, all on public information.

**Checkpoint soup.** The run's late exports `u = 7500, 8100, 8400, 8700, 9000, 9600, 9900, 10144`
lie in one basin (pairwise cosine similarity of the flattened policy weights ≥ 0.995). Their FP64 mean, cast to
FP32 and exported with the original exporter, is `enhanced_actor.npz`; `scripts/make_soup.py`
reproduces it byte for byte. With the release sampler it scored 111/128 (BT 2017.93) on the standard
128 games, but 196/256 (BT 1871.65) on the 256-game hold-out: the standard slice favours it.

**`gate_sharp` sampler** (`runtime/apex18m_decision.py`, settings in `weights/decision.json`).
The release sampler keeps P(WAIT) and divides only the conditional card and tile logits by 0.5.
`gate_sharp` separates the three decisions:

* *Gate.* With `L = logsumexp(legal card logits) − WAIT logit` and own elixir `m`, the play
  log-odds become `2.3 · (L + 1.8) − 1.8 + clip((m − 9.2) / 0.7, 0, 1)`. On 43,581 actionable
  self-play states, states the network played in under 3 % of the time drop from a mean play
  probability of 0.500 % to 0.0147 %, states at 14 % or more rise from 56.60 % to 76.55 %: play is
  concentrated on confident moments, and a full elixir bar is not left idle.
* *Card and tile.* Conditional card temperature 0.28; tile temperature 0.20 for troops and
  buildings, 0.25 for spells.
* *Spell finish.* In overtime, in the closing ticks of regulation or on the king tower, a spell
  whose EffectOracle crown-damage channel (quantised to 500/32 HP, in-flight damage included)
  covers the remaining HP of a low enemy tower is cast directly; in overtime an affordable
  two-spell combination counts too, the second spell being decided again on the next public
  packet. Rules keep it from spending a defensive reserve while a tower may fall anyway.

The settings were chosen with paired self-play duels against the soup on training decks and the
standard slice (BF16 TPU batches, with a CPU/PyTorch equivalence check of the distributions, max probability difference
2.4e-7), frozen and registered before the hold-out was scored. An ablation with the same finish
rule but the release gate and temperatures scored 17 points less over 384 games (hold-out −20,
paired p = 0.0033), so the joint calibration carries most of the gain.

**`safe_crown`** (`best_actor.npz`) is the soup with 515 coefficients changed: the 512-d action
projection `4_heads/act_out` and `4_heads/wait_bias`, distilled by L-BFGS (FP64) towards a
calibrated-sampler teacher on public self-play states, and two entries of the public physics
weights `4_heads/alpha_phys`. It runs with the unmodified `Apex18MActor` and `STANDARD = (1.0, 0.5, 0.5)`.
Do not apply `decision.json` on top of it; the calibration would be applied twice.

**Evaluation.** Wave-3 panel as in section 6, extended to 24 clusters (128 standard + 256
hold-out) plus 128 games drawn after selection; per-cluster records, paired bootstrap (100,000
stratified resamples) and exact randomisation tests are in `weights/evidence/`. Over all 512
games `gate_sharp` scored 437/512, BT 1989.96 ± 32.75, against 404/512, BT 1906.22 for the soup
with the release sampler on the same games (+33 points, p = 0.00097). Its decisions take 9.71 ms
on average when a play is legal (RTX 4060 Laptop GPU), and 112 sampled states per policy showed
0 differing packet bits, logit bits or actions under private-state perturbation.

