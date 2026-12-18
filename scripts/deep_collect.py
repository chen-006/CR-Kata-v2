"""Check timed duels and three examiner records, then fit paired local BT.

A duel directory prefix such as /tmp/a expands to /tmp/a64, /tmp/a128.
Use --duels prefix1 prefix2 for disjoint additional direct openings.
In --adaptive mode, pass the actual duel directories without suffixes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.deep_rating import BOTS, report

NAMES = {"golem": "golemsmash_latest", "r3": "kata_r3_102m_u2300", "ppo": "cr_rl_public_ppo_724m"}
REFERENCE = "kata_v2_u099002_ea8dae5fc452_z5gBM_wAAHAAUABkAAABkAAAAAADIAA"


def check(condition, key):
    if not condition:
        raise ValueError(f"Unexpected or incomplete data for {key}")


def read(path, digest=None):
    data = path.read_bytes()
    if digest:
        check(hashlib.sha256(data).hexdigest() == digest, path)
    return [json.loads(line) for line in data.splitlines()]


def opening(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]


def wave_key(game):
    return int(game["match_key"].split("|c")[1].split("|")[0]), game["slot"]


def pack(player, opponent, pair, slot, key, points, peak=None):
    row = dict(player=player, opponent=opponent, pair=pair, slot=slot, opening=key,
               points=points, overrun=peak is not None and peak >= 250.)
    if peak is not None:
        row["peak"] = peak
    return row


def check_auto(n, depth, extra, key):
    check(len(extra) == 4, key)
    roots, waves, policy, stop = extra
    check(0 <= depth <= 5 and 0 <= roots <= 4*576+3 and 0 <= policy <= n-roots
          and waves >= 0 and isinstance(stop, str), key)
    check(not depth or (waves and roots >= 2), key)


def direct(path, budget):
    run = json.loads((path/"run.json").read_bytes())["config"]
    summary = json.loads((path/"summary.json").read_bytes())
    cfg = json.loads(run["search"])
    auto = budget == "auto"
    check(run["timed"] and run["split"] == "test", path)
    if auto:
        check(cfg["evals"] is None and run.get("adaptive"), path)
    else:
        check(cfg["evals"] == budget and cfg["deep"], path)
    rows = read(path/"games.jsonl")
    ticks = defaultdict(list)
    times = defaultdict(list)
    for gid, side, tick, slot, pos, n, why, ms, depth, *small in read(path/"timed.jsonl"):
        if auto:
            check_auto(n, depth, small, (path, gid, tick))
        else:
            check(0 <= n <= budget and 0 <= depth <= 3 and
                  (not small or len(small) == 1 and 0 <= small[0] <= n), (path, gid, tick))
        check(math.isfinite(ms) and ms >= 0, path)
        ticks[gid, side].append(tick)
        times[gid, side].append(ms)
    check(len(rows) == summary["games"] == 2*run["pairs"], path)
    check(sum(map(len, ticks.values())) == summary["search"]["calls"], path)
    check({r["pair"] for r in rows} == set(range(run["offset"], run["offset"]+run["pairs"])), path)
    for row in rows:
        key = row["game"], row["seat"]
        check(not row["faults"] and not row["refused"] and row["result"] in (-1, 0, 1), key)
        check(ticks.pop(key) == list(range(0, row["ticks"], 5)), key)
        ident = opening([row[k] for k in ("seed", "left", "right")])
        yield pack(str(budget), "base", row["pair"], key[1], ident,
                   .5+.5*row["result"], max(times[key]))
    check(not ticks, path)


def validate_wave(game, cid, examiner):
    i, slot = wave_key(game)
    check(slot in (0, 1) and game[f"p{slot}"] == cid and game[f"p{1-slot}"] == examiner,
          game["match_key"])
    check(game["status"] == "ok" and game["valid"] and game["ended"]
          and not game["faults"] and not game["timeouts"], game["match_key"])
    check(game["score0"] == {0: 1., 1: 0., -1: .5}[game["winner"]], game["match_key"])
    ident = opening([game[k] for k in ("seed", "deck_pair_id", "blue_deck_id",
                                      "red_deck_id", "opening", "policy_seeds")])
    return ident, (1-game["score0"] if slot else game["score0"])


def wave(folder, reference, budget, opponent):
    auto = budget == "auto"
    name = NAMES[opponent]
    prefix = folder / f"{opponent}_{budget}"
    info = json.loads(prefix.with_suffix(".json").read_bytes())
    games = read(prefix.with_suffix(".jsonl"), info["games_sha"])
    events = read(prefix.with_suffix(".timed.jsonl"), info["timed_sha"])
    check(info["budget"] == budget and len(events) == info["summary"]["calls"], prefix)
    if auto:
        check(info["config"]["evals"] is None and info["config"]["deep"], prefix)
    check(len(games) == 2*info["pairs"] and info["opponent"] == name, prefix)
    grouped = defaultdict(list)
    for i, slot, tick, a, p, n, depth, reason, *tail in events:
        if auto:
            check(len(tail) == 7 and tail[0] == 0, prefix)
            check_auto(n, depth, tail[1:-2], (prefix, i, slot, tick))
        else:
            small = 0 if len(tail) == 2 else tail[0]
            check(len(tail) in (2, 3) and 0 <= small <= n <= budget and 0 <= depth <= 3, prefix)
        check(0 <= tail[-2] <= tail[-1] and math.isfinite(tail[-1]), prefix)
        grouped[i, slot].append((tick, a, p, tail[-1]))
    path = reference/f"vs_{name}.jsonl"
    receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
    ref = {wave_key(g): g for g in read(path, receipt["sha256"])}
    for game in games:
        i, slot = wave_key(game)
        check(info["offset"] <= i < info["offset"] + info["pairs"], prefix)
        ident, points = validate_wave(game, "apex_auto" if auto else f"deep_{budget}", name)
        ident0, baseline = validate_wave(ref[i, slot], REFERENCE, name)
        check(ident == ident0, game["match_key"])
        calls = grouped.pop((i, slot))
        check([r[0] for r in calls] == list(range(0, game["ticks"], 5)), prefix)
        side = ("blue", "red")[slot]
        check([(r[0], r[2]) for r in calls if r[1]] ==
              [(a[0], 18*a[3]+a[2]) for a in game[side+"_actions"]], prefix)
        peak = game[side+"_max_step_ms"]
        check(math.isfinite(peak) and max(r[3] for r in calls) <= peak+.01, prefix)
        yield pack(str(budget), opponent, i, slot, ident, points, peak)
        if auto or budget == 64:
            yield pack("base", opponent, i, slot, ident, baseline)
    check(not grouped, prefix)


def collect(duels, waves, reference, adaptive=False):
    rows = []
    bots = ("auto",) if adaptive else BOTS
    for n in (("auto",) if adaptive else (64, 128)):
        for prefix in duels:
            rows.extend(direct(prefix if adaptive else Path(str(prefix)+str(n)), n))
        for folder in ([waves] if isinstance(waves, Path) else waves):
            for key in NAMES:
                rows.extend(wave(folder, reference, n, key))
    ratings = {k: report(rows, strict=k == "strict", bots=bots) for k in ("raw", "strict")}
    return rows, ratings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duels", nargs="+", required=True, type=Path)
    parser.add_argument("--waves", nargs="+", required=True, type=Path)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows, ratings = collect(args.duels, args.waves, args.reference, args.adaptive)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"matched.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (args.out/"bt.json").write_text(json.dumps(ratings, indent=2)+"\n", encoding="utf8")
    for mode, r in ratings.items():
        print(mode, r["rating"], r.get("delta128_64", r["intervals"].get("auto")))
