# Third-party material in CR-BT512 Wave-3 v1

The benchmark zip redistributes the examiner opponents below **unmodified, for offline evaluation
only**. Each keeps its own license; the full license and NOTICE texts travel with the files inside
the zip under `clash-royale/eval_roster/<folder>/` (see also `eval_roster/manifest.json` and the
`FROZEN_PROVENANCE.json` / `S1_PROVENANCE.json` records with source commits and SHA-256).
The MIT License of this repository does not cover them.

| examiner (BT512 id) | source | license | in the zip |
|---|---|---|---|
| **Buttercup by B)** (`buttercup`) | [beeahk/buttercup-clash-royale-ai-model](https://huggingface.co/beeahk/buttercup-clash-royale-ai-model) | Buttercup Attribution License, © 2026 B) | `buttercup/` (`buttercup-e8.pt`, adapter, vendor code, `LICENSE`) |
| Everlight (`first_light_cr`) | [Jaasssoooonnnnn/FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) | Apache-2.0, FirstLight CR contributors | `first_light_cr/` (`LICENSE`, `NOTICE`) |
| RoyaleFish B v275 (`royale_fish_b_v275`) | [fabiospalla9-tech/RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish) | Apache-2.0, RoyaleFish contributors (fine-tuned from FirstLight CR) | `royale_fish_v4/` (`LICENSE`, `NOTICE`) |
| Moonlight PPO basic 128 (`cr_bench_moonlight`) | [Sterling-Wong/CR-online-benchmark](https://github.com/Sterling-Wong/CR-online-benchmark/releases/tag/s0-ppo-basic-128-v1) | Apache-2.0 (incorporates MoonlightCR / CRForge code, see NOTICE) | `cr_benchmark_bots/` (`LICENSE`, `upstream/.../NOTICE`) |
| Master m169 (`cr_bench_master_m169`) | [Sterling-Wong/CR-online-benchmark](https://github.com/Sterling-Wong/CR-online-benchmark) @ `f37b847` | Apache-2.0 | `cr_benchmark_bots/bin/master_m169.exe`, `upstream_s1/LICENSE` |
| PPO 724M (`cr_rl_public_ppo_724m`) | [Superbaaaaber/cr-rl-public](https://github.com/Superbaaaaber/cr-rl-public) | MIT, © 2026 zhangjianingmartin | `cr_rl_public/` (`LICENSE`) |
| GolemSmash latest (`golemsmash_latest`) | [willyy5/GolemSmash](https://huggingface.co/willyy5/GolemSmash) @ `d7f3ee9` | MIT | `golemsmash_v2/` (`LICENSE`) |
| Kata R3 102M u2300 (`kata_r3_102m_u2300`) | earlier model by the authors of this repository | The frozen manifest lists `internal`. No separate license for these weights is specified. | `docs/next_flagship/local_inbox_r3/` |

Other bundled pieces:

* CRForge V4 card vocabularies (`eval_roster/crforge_v4_vocabs/`): MIT, © 2026 Liliana Xi.
* The crsim engine (`clash-royale/sim/`) is a port of [voonhous/crforge](https://github.com/voonhous/crforge)
  under Apache-2.0 (see [`sim/NOTICE`](../sim/NOTICE) in this repository).
* Game data tables (`clash-royale/tables/`, `sim/build/tables_*.bin`, Buttercup `vendor/generated/`) are
  facts about the game owned by Supercell; no license here grants rights to them.
* Python packages (`requirements.txt`, PyTorch) are **not** bundled; they are installed from
  PyPI / download.pytorch.org under their own licenses (NumPy, SciPy, PyTorch, protobuf, psutil,
  zstandard, colorama: BSD-style; JAX, jaxlib, ml_dtypes, flatbuffers, etils: Apache-2.0;
  onnxruntime, opt_einsum, PyYAML: MIT; tqdm: MPL-2.0/MIT; packaging: Apache-2.0/BSD).

## Credit

This benchmark uses **Buttercup by B)** as an examiner. The credit does not imply that B), or any
other author listed above, made, supports or endorses this project or its results.

## Disclaimer

Clash Royale is a game created and published by Supercell Oy. "Clash Royale", "Supercell" and
related names are trademarks of Supercell Oy. This is an independent, non-commercial research
project, not affiliated with, endorsed by, or associated with Supercell, and it does not interact
with the live game. Examiner materials must not be used as training or self-play data.
