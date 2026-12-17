# weights/

Small manifests, `decision.json` and the evaluation evidence live in git; the binaries are
attached to the [v1.2.0 release](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.2.0)
(networks) and the [v1.1.0 release](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0)
(training state). Every archive has a JSON sidecar with the same stem that pins its SHA-256; the
loaders refuse anything that does not match.

## Three sets, do not mix them

| set | files | use with | result |
|---|---|---|---|
| **1. `gate_sharp`, recommended** | `enhanced_actor.npz` + `enhanced_actor.json` + `decision.json` | `runtime/apex18m_decision.py` (`sample_action`) | 437/512 · 85.35 % · BT **1989.96 ± 32.75**; strict unseen decks 222/256 · 86.72 % · BT 2015.49; +83.74 BT over the soup with the release sampler, p = 0.00097 |
| **2. `safe_crown`, pure drop-in** | `best_actor.npz` + `best_actor.json` | unmodified `Apex18MActor.sample_action`, `STANDARD = (1.0, 0.5, 0.5)` | 316/384 · BT 1960.90 ± 34.83; standard 128: 112/128 · BT 2028.86 (gain over the soup +40.5 BT, not significant) |
| **3. `u = 8100` training state (v1.1.0)** | `actor_u008100` + `aux_heads_u008100` + `train_bundle_u008100` + `train_opt_u008100` | value head at inference, `train_cr.run --init-from/--init-opt` | standard 128: 108/128 · BT 1975.45 |

* `decision.json` pins `enhanced_actor.npz` by `npz_sha256`. Do **not** apply it to
  `best_actor.npz`: that network already has a calibrated head and would be calibrated twice
  (`crsim_v4_min.py --verify` refuses the combination).
* `aux_heads_u008100.npz` is bound to `actor_u008100.npz` by `actor_sha256`. Do **not** pair it
  with `enhanced_actor.npz` or `best_actor.npz` (the loader refuses it).
* All three use the same `static_tab_v4.npy`, `card_desc_v4.npy`, engine and Schema 4.2.

`gate_sharp` over all 512 games, wins–losses (no draws): Master 64–0, Buttercup 62–2,
Everlight 60–4, Moonlight 59–5, RoyaleFish 57–7, PPO-724M 50–14, R3-102M 44–20, GolemSmash 41–23.
Mean decision time with a legal play 9.71 ms (RTX 4060 Laptop GPU). Methods and caveats:
[README](../README.md#results), [architecture §9](../docs/ARCHITECTURE_AND_TRAINING.md#9-v120-checkpoint-soup-and-public-decision-calibration).

| file | in git | size | SHA-256 | what it is |
|---|:---:|---:|---|---|
| `decision.json` | yes | 436 B | `7dcf0e9c…8f5ddd` | gate_sharp `Settings`, mode code, pinned actor |
| `enhanced_actor.json` | yes | 1 KB | manifest | pins every digest of `enhanced_actor.npz` |
| `best_actor.json` | yes | 1 KB | manifest | pins every digest of `best_actor.npz` |
| `evidence/wave3.json` | yes | 42 KB | | 384-game Wave-3 record of the four finalists (standard + hold-out) |
| `evidence/extra.json` | yes | 30 KB | | post-selection 128 games, strict unseen-deck 256, all 512, paired tests |
| `evidence/privacy_latency.json` | yes | 9 KB | | private-perturbation checks and decision latency |
| `actor_u008100.json` | yes | 1 KB | manifest | pins every digest of the v1.1.0 inference actor |
| `RESULTS_u8100.json` | yes | 6 KB | | Wave-3 128-game evaluation record of `u = 8100` |
| `aux_heads_u008100.json` | yes | 1 KB | manifest | binds the aux heads to `actor_sha256` |
| `train_bundle_u008100.json` | yes | 2 KB | manifest | clocks, schedule, source config, all digests |
| `train_opt_u008100.json` | yes | 1 KB | manifest | optimizer step counters, binds to the bundle |
| `enhanced_actor.npz` | v1.2.0 | 75.3 MiB | `481a3f3a…6adfb64` | FP64 soup of 8 exports (98 tensors, no aux) |
| `best_actor.npz` | v1.2.0 | 75.3 MiB | `15b6e066…5d60a` | `safe_crown` (98 tensors, no aux) |
| `static_tab_v4.npy` | v1.2.0, v1.1.0 | 512 KiB | `c98bb7b8…58848b` | static card/entity table |
| `card_desc_v4.npy` | v1.2.0, v1.1.0 | 48.5 KiB | `26935ca7…16082a5` | card descriptor table |
| `actor_u008100.npz` | v1.1.0 | 75.3 MiB | `f6cdb929…3b539e` | inference actor (98 tensors, no aux) |
| `aux_heads_u008100.npz` | v1.1.0 | 689 KiB | `45ccf4bc…a551c6` | public value head + 2 auxiliary heads |
| `train_bundle_u008100.npz` | v1.1.0 | 102.5 MiB | `4dc7dbeb…69c5dc` | every trainable tensor: actor (101) + critic (33) |
| `train_opt_u008100.npz` | v1.1.0 | 354.8 MiB | `a91af164…14e81d` | AdamW / PPG moments and step counters |

Pick what you need:

```sh
# gate_sharp and safe_crown (about 151 MiB)
gh release download v1.2.0 -R chen-006/CR-Kata-v2 -D weights \
   -p enhanced_actor.npz -p best_actor.npz -p static_tab_v4.npy -p card_desc_v4.npy
# v1.1.0 actor + public value head (76 MiB)
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights -p actor_u008100.npz -p aux_heads_u008100.npz
# continue training from u = 8100 (bundle 102.5 MiB, optimizer state 354.8 MiB)
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p train_bundle_u008100.npz -p train_opt_u008100.npz
```

or with curl:

```sh
for f in enhanced_actor.npz best_actor.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.2.0/$f
done
for f in actor_u008100.npz aux_heads_u008100.npz train_bundle_u008100.npz train_opt_u008100.npz; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f
done
```

The JSON sidecars are already in this folder (they are also attached to the releases).

## Checks

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu --actor weights/enhanced_actor.npz
python -I -B runtime/apex18m_torch.py --self-test --device cpu --actor weights/best_actor.npz
python -I -B runtime/crsim_v4_min.py --verify --device cpu --decision weights/decision.json
python -I -B runtime/crsim_v4_min.py --verify --device cpu --actor weights/best_actor.npz
python -I -B runtime/apex18m_torch.py --self-test --device cpu                          # actor
python -I -B runtime/apex18m_torch.py --self-test --device cpu --aux-heads weights/aux_heads_u008100.npz
python -I -B runtime/apex18m_torch.py --self-test --device cpu --actor weights/train_bundle_u008100.npz
```

The trainer verifies `train_bundle` and `train_opt` completely when it loads them
(`train_cr/bundle.py`): format, exact member set, shapes and dtypes, finiteness, the archive
SHA-256, the per-group digests, the four engine fingerprints and the bundle ↔ optimizer binding.
Table digests are computed over the little-endian row-major array bytes, without the NPY header;
a group digest is SHA-256 over the raw bytes of its arrays in sorted key order.

## Formats

* **`decision.json`**. `actor` (file name next to it), `settings` (the 11 fields of
  `apex18m_decision.Settings`: gate slope `g`, pivot `p`, intercept `b`, card temperature `o`,
  troop tile temperature `t`, spell tile temperature `s`, spell preference `f`, full-elixir push
  `u`, reserve `q`, spell ranking `rank`, finish mode `finish`), `mode` (canonical code,
  `Settings.encode()`), `npz_sha256` and `actor_sha256` of the bound actor.
* **`enhanced_actor`, `best_actor`** are `cr_clean_7way_v1` like `actor_u008100`. Their `update`
  fields (99002, 99143) are local recipe ids, not PPO updates.
* **`cr_clean_7way_v1`** (`actor_u008100`). Profile `apex_18m_7way`, 19,590,225 parameters,
  Schema 4.2, `ghost_horizon=60`, `ghost_idle_mode=1`, `cap_tile=10.0`, default evaluation
  temperatures `(1.0, 0.5, 0.5)`.
* **`cr_clean_aux_heads_v1`** (`aux_heads_u008100`, 176,128 parameters).
  `4_heads/aux_val [512, 54]`: columns 0–50 are the HL-Gauss value logits over centers
  `arange(-25, 26) * 0.06` (−1.5 … 1.5), columns 51–53 a terminal-only loss/draw/win auxiliary;
  `4_heads/aux_belief [512, 288]` (opponent hand, elixir and HP-delta predictions) and
  `2_grid/aux_spatial_half [256, 4]` (occupancy probe). Bound to the actor by `actor_sha256`.
* **`cr_clean_train_bundle_v1`** (`train_bundle_u008100`). `actor/*` = the 98 policy tensors +
  the 3 auxiliary heads, `critic/*` = the 33 tensors of the 6,956,800-parameter
  Crit-Z2-DualLane-Fast critic (`critic_layers = 2`), `STATIC_TAB [2048, 64]`. The manifest records
  `update = 8100`, `frames = 796,262,400`, the schedule at that point (`beta_prior`, `beta_tile`,
  stage), the run's training flags at that point (`source_config`) and every digest. The PyTorch
  runtime accepts this file directly as an actor and then also has the value head.
* **`cr_clean_train_opt_v1`** (`train_opt_u008100`). `actor_m/*`, `actor_v/*`, `ppg_m/*`,
  `ppg_v/*`, `critic_m/*`, `critic_v/*` (FP32) and `actor_t`, `ppg_t`, `critic_t` (int32).
  `optimizer_steps = [61176, 122408, 7648]` in the order actor, critic, PPG.
  `bundle_sha256` must equal the bundle's `npz_sha256`.

Archives are uncompressed ZIPs with fixed timestamps, so the same tensors always produce the
same bytes. The `u = 8100` tensors were extracted from the training checkpoint of the released
run; the policy part is bit-identical to `actor_u008100.npz` (same `actor_sha256`).
