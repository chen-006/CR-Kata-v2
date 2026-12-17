# weights/

Small manifests live in git; the binaries are attached to the
[v1.1.0 release](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0). Every archive has a
JSON sidecar with the same stem that pins its SHA-256; the loaders refuse anything that does not
match.

| file | in git | size | SHA-256 | what it is |
|---|:---:|---:|---|---|
| `actor_u008100.json` | yes | 1 KB | manifest | pins every digest of the inference actor |
| `RESULTS_u8100.json` | yes | 6 KB | | Wave-3 128-game evaluation record |
| `aux_heads_u008100.json` | yes | 1 KB | manifest | binds the aux heads to `actor_sha256` |
| `train_bundle_u008100.json` | yes | 2 KB | manifest | clocks, schedule, source config, all digests |
| `train_opt_u008100.json` | yes | 1 KB | manifest | optimizer step counters, binds to the bundle |
| `actor_u008100.npz` | release | 75.3 MiB | `f6cdb929…3b539e` | inference actor (98 tensors, no aux) |
| `static_tab_v4.npy` | release | 512 KiB | `c98bb7b8…58848b` | static card/entity table |
| `card_desc_v4.npy` | release | 48.5 KiB | `26935ca7…16082a5` | card descriptor table |
| `aux_heads_u008100.npz` | release | 689 KiB | `45ccf4bc…a551c6` | public value head + 2 auxiliary heads |
| `train_bundle_u008100.npz` | release | 102.5 MiB | `4dc7dbeb…69c5dc` | every trainable tensor: actor (101) + critic (33) |
| `train_opt_u008100.npz` | release | 354.8 MiB | `a91af164…14e81d` | AdamW / PPG moments and step counters |

Pick what you need:

```sh
# inference (about 76 MiB)
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p actor_u008100.npz -p static_tab_v4.npy -p card_desc_v4.npy
# + public value head (689 KiB more)
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights -p aux_heads_u008100.npz
# continue training from u = 8100 (bundle 102.5 MiB, optimizer state 354.8 MiB)
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p train_bundle_u008100.npz -p train_opt_u008100.npz
```

or with curl:

```sh
for f in actor_u008100.npz static_tab_v4.npy card_desc_v4.npy aux_heads_u008100.npz \
         train_bundle_u008100.npz train_opt_u008100.npz; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f
done
```

The JSON sidecars are already in this folder (they are also attached to the release).

## Checks

```sh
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
