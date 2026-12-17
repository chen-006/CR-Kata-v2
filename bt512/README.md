# CR-BT512 · Wave-3 v1 benchmark

[中文](README_CN.md)

A frozen, self-contained benchmark for comparing Clash Royale bots on the crsim engine. One
command re-scores the archived games; others replay all 512 games for this repository's
champion or for **your own bot**. The package ships the engine, the eight examiner opponents,
the 1,760-game calibration pool and the raw game logs behind the published result.

| | |
|---|---|
| Download | [`CR-BT512-Wave3-v1.zip`](https://github.com/chen-006/CR-Kata-v2/releases/download/bt512-wave3-v1/CR-BT512-Wave3-v1.zip) (993 MiB) from release [`bt512-wave3-v1`](https://github.com/chen-006/CR-Kata-v2/releases/tag/bt512-wave3-v1) |
| Zip SHA-256 | `362f82a9a7e2c0e59bb1dec90acaf0aa51acc3d61ee0b874a79f8ee95ee5fe2b` ([file](CR-BT512-Wave3-v1.zip.sha256)) |
| Inner checksums | [`PACKAGE_SHA256SUMS.txt`](PACKAGE_SHA256SUMS.txt), 378 files, identical to `SHA256SUMS.txt` inside the zip |
| Reference result | `gate_sharp` (v1.2.0): **BT 1989.96 ± 32.75, 437/512** ([`reference_result.json`](reference_result.json)) |
| Third-party material | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — includes **Buttercup by B)** |

When you report a number, report **Wave-3 BT512 v1, BT ± SE, points / 512, W-D-L against each of
the eight examiners, and the SHA-256 of your candidate files**, and keep the raw logs under
`runs/`. SE is the standard error of the fit, not a tolerance for re-runs.

## Get it

```powershell
$env:HTTPS_PROXY = 'http://127.0.0.1:10809'      # only if you need a proxy; adjust for your machine
python bt512/fetch_bt512.py D:\bench              # download, check zip SHA-256, unpack, check 378 files
```

Or download the zip from the release page yourself, unpack it to a **short ordinary path** such as
`D:\CR-BT512`, and let `benchmark.py check` verify it. Do **not** unpack under `%TEMP%`: antivirus /
ACLs there have blocked the bundled `master_m169.exe` (`WinError 5` / `Permission denied`), while
the same files work from an ordinary folder.

## Environment (Windows x64)

64-bit Python 3.12 (tested 3.12.10), Microsoft VC++ x64 runtime, and for `smoke` / `replay` an
NVIDIA GPU with BF16 and a driver supporting CUDA 13.0. Python packages are not bundled:

```powershell
cd D:\bench\CR-BT512
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

## Commands

Run only the top-level `benchmark.py`; it verifies all 378 checksums first. One evaluation
process at a time.

| command | device | what it does |
|---|---|---|
| `benchmark.py check` | CPU, ~15 s | verifies files, schedule, candidate/examiner identities, every group log and the calibration pool, re-fits BT and compares with the archived result. Prints `BT512 1989.96`, writes `runs/reference.json`. No games are played. |
| `benchmark.py smoke [--bot F]` | GPU | one side-swapped pair against each examiner (16 games). Environment check only, no BT. `--only ID ...` limits examiners. |
| `benchmark.py replay [--bot F] --out DIR` | GPU | plays all 512 games and scores them. `gate_sharp` took ~47 min of game time on an RTX 4060 Laptop 8 GB, plus loading. |
| `benchmark.py score [--bot F] --out DIR` | CPU | re-scores a complete output directory. Use the same candidate arguments as `replay`. |

An interrupted `replay` resumes with the same command, reusing every complete group whose
receipt checks out. Start a re-play in an empty directory. A fixed schedule and fixed seeds do
not remove every hardware, driver or floating-point difference: only the same set of logs is
required to give the same score.

## Plug in your bot

Copy [`example_bot.py`](example_bot.py) outside the package and edit it. A new `Bot` is created
per game:

* `reset(*, side, deck, seed)` — use the provided in-game `seed` for any randomness.
* `act(words, effects, tick, names, legal, tiles)` — public observation V4 (`words`, `effects`),
  current `tick`, the four hand card `names`, `legal` (6 options) and `tiles` (placement masks).
  Return `None` to wait, or `(i, t)`: `i` in 0–3 is the physical hand slot and `t = y*18 + x`
  must satisfy `tiles[i, t]`; `i` = 4 or 5 is an ability with `t = 0`. Always check
  `legal[i]`. See [`adapter.py`](adapter.py) and `clash-royale/sim/OBSERVER_ABI_4.md` inside the
  package.

```powershell
Copy-Item example_bot.py ..\my_bot.py
& $py benchmark.py smoke  --bot ..\my_bot.py
& $py benchmark.py replay --bot ..\my_bot.py --out runs/mine
& $py benchmark.py score  --bot ..\my_bot.py --out runs/mine
```

`result.json` holds the total, per-examiner results, behaviour statistics and group summaries.
`--actor X.npz` (with a matching `X.json`, `cr_clean_7way_v1` format) evaluates a pure network
instead; running without `--bot` / `--actor` is the full `gate_sharp` decision logic. Do not
present the enhanced weights run as a pure network.

Rules for candidates: the bot runs **in-process**, so run only code you trust. It must not read
opponent files, referee-private state or game logs. If weights or dependencies change, use a new
output directory and record their hashes yourself.

## Fixed protocol

* crsim 17.456.261210, public observation V4, a decision every 5 ticks, at most 7,200 ticks,
  forecast window 60, `idle_mode` 1, no online time limit.
* 16 decks; 8 examiners × 64 games, in side-swapped groups of 16. Clusters 0–23 first, then
  24, 25, 26, 27, 28, 29, 30 and 41. Neither deck of the last eight clusters appears in the
  development slice 0–7, but the full 512 contains that slice, so it is **not** a fully blind
  hold-out. 128- or 384-game quick runs are not BT512 results.
* Faults, illegal actions, missing, duplicated or mis-seeded games void the official score.
* The 512 games are fitted together with the frozen 1,760 calibration games (Bradley–Terry,
  win 1 / draw 0.5 / loss 0), anchored at FirstLight CR (Everlight) = 1500. Original
  implementation: `labkit/eval/bt_pool.py`; schedule and adapters: `clash-royale/arena/kata_v2_eval`;
  bonus games and history: `clash-royale/review_tmp/sprint3h_gpt63`. Keep the directory layout,
  scripts address files relatively.
* Examiners: Buttercup by B), Everlight (FirstLight CR), RoyaleFish B v275, Moonlight, Master m169,
  PPO 724M (cr-rl-public), Kata R3 102M u2300, GolemSmash latest. `eval_roster/manifest.json`
  lists other historical entries that are not part of BT512.
* **Evaluation only.** Do not mix examiner code, models or logs into training or self-play data.

## Reference result (`gate_sharp`, re-scored by `check`)

| examiner | W-D-L | examiner | W-D-L |
|---|---:|---|---:|
| Buttercup by B) | 62-0-2 | Master m169 | 64-0-0 |
| Everlight (FirstLight CR) | 60-0-4 | PPO 724M | 50-0-14 |
| RoyaleFish B v275 | 57-0-7 | Kata R3 u2300 | 44-0-20 |
| Moonlight | 59-0-5 | GolemSmash latest | 41-0-23 |

BT512 1989.96, SE 32.75, 95 % CI 1923.4 – 2054.2, 437/512, 0 faults / timeouts / illegal actions.
Every examiner was also re-played side-swapped on the release package; the full 512 games were
not re-played for this release.
