"""Bradley-Terry for a matched four-opponent experiment, in local BT units.

The released gate_sharp is fixed at zero. The fixed or adaptive variants only
play that reference and three named examiners. The reference bridge uses
the very same examiner games by schedule key. No global ladder anchors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCALE = 400. / np.log(10.)
EXAMINERS = ("golem", "r3", "ppo")
BOTS = ("64", "128")


def layout(bots):
    if bots not in (BOTS, ("auto",), ("128", "auto")):
        raise ValueError("Use 64 and 128, adaptive alone, or 128 and adaptive")
    free = (*bots, *EXAMINERS)
    edges = tuple((a, b) for b in ("base", *EXAMINERS) for a in
                  (bots if b == "base" else ("base", *bots)))
    return free, edges


FREE, EDGES = layout(BOTS)


def validate(rows, bots=BOTS):
    """Return score pairs indexed by opponent, opening, candidate, seat."""
    _, edges = layout(bots)
    book = {k: {} for k in ("base", *EXAMINERS)}
    for r in rows:
        a, b = r["player"], r["opponent"]
        if (a, b) not in edges:
            raise ValueError(f"Unexpected comparison {a} vs {b}")
        k = r["pair"]
        pair = book[b].setdefault(k, {})
        side = r["slot"]
        if (side not in (0, 1) or r["points"] not in (0., .5, 1.) or
                type(r["overrun"]) is not bool or (a, side) in pair):
            raise ValueError("Invalid or duplicate match")
        pair[a, side] = r
    for b, pairs in book.items():
        if not pairs:
            raise ValueError(f"Missing opponent {b}")
        players = bots if b == "base" else ("base", *bots)
        for k, pair in pairs.items():
            if set(pair) != {(a, i) for a in players for i in (0, 1)}:
                raise ValueError(f"Incomplete opening {b} {k}")
            for i in (0, 1):
                if len({pair[a, i]["opening"] for a in players}) != 1:
                    raise ValueError(f"Unmatched opening {b} {k} {i}")
    return book


def fit(points, counts, prior=400., *, bots=BOTS):
    """Newton iterations in natural-logit units with independent normal priors."""
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("A positive finite prior is required")
    free, edges = layout(bots)
    design = np.array([[int(a == k) - int(b == k) for k in free] for a, b in edges], float)
    precision = (SCALE / prior) ** 2
    theta = np.zeros((len(points), len(free)))
    for _ in range(36):
        p = 1. / (1. + np.exp(-np.clip(theta @ design.T, -50., 50.)))
        gradient = (p * counts - points) @ design + precision * theta
        hessian = (design.T * (counts * p * (1. - p))[:, None, :]) @ design
        hessian += precision * np.eye(len(free))
        update = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        theta -= update
        if np.max(np.abs(update)) < 1.e-9:
            break
    else:
        raise RuntimeError("No BT convergence")
    return theta*SCALE, np.linalg.inv(hessian[0])*SCALE**2


def report(rows, *, strict=True, repeats=5000, seed=184257, prior=400., bots=BOTS):
    if repeats < 2:
        raise ValueError("Need at least two resamples")
    free, edges = layout(bots)
    book = validate(rows, bots)
    rng = np.random.default_rng(seed)
    totals = np.zeros((1+repeats, len(edges)))
    counts = np.zeros(len(edges))
    matches = {}
    for b, pairs in book.items():
        size = len(pairs)
        # Draw opening clusters (both legs and all variants) together.
        idx = rng.integers(0, size, (repeats, size))
        matches[b] = {}
        for j, (a, opponent) in enumerate(edges):
            if opponent != b:
                continue
            games = [pair[a, i] for pair in pairs.values() for i in (0, 1)]
            pts = np.array([0. if strict and r["overrun"] else r["points"] for r in games])
            whole = pts.reshape(-1, 2).sum(1)
            totals[0, j] = whole.sum()
            totals[1:, j] = whole[idx].sum(1)
            counts[j] = len(pts)
            matches[b][a] = dict(w=int((pts == 1.).sum()), d=int((pts == .5).sum()),
                                 l=int((pts == 0.).sum()), points=float(pts.sum()),
                                 games=len(pts), overrun_games=sum(r["overrun"] for r in games))
    ratings, cov = fit(totals, counts, prior, bots=bots)
    result = dict(strict=strict, prior_sd=prior, seed=seed, repeats=repeats, matches=matches,
                  anchor="base", scale=float(SCALE), rating={"base": 0.},
                  intervals={}, standard_error={})
    for i, bot in enumerate(free):
        result["rating"][bot] = round(float(ratings[0, i]), 2)
        result["intervals"][bot] = np.percentile(ratings[1:, i], [2.5, 97.5]).round(2).tolist()
        result["standard_error"][bot] = round(float(np.sqrt(cov[i, i])), 2)
    if len(bots) == 2:
        delta = ratings[:, 1]-ratings[:, 0]
        result[f"delta{bots[1]}_{bots[0]}"] = dict(
            estimate=round(float(delta[0]), 2),
            paired_95=np.percentile(delta[1:], [2.5, 97.5]).round(2).tolist(),
            standard_error=round(float(np.sqrt(cov[0, 0]+cov[1, 1]-2*cov[0, 1])), 2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Matched JSONL results")
    p.add_argument("--prior", type=float, default=400.)
    p.add_argument("--repeats", type=int, default=5000)
    p.add_argument("--out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--adaptive", action="store_true", help="Fit only the time-controlled bot")
    mode.add_argument("--adaptive-vs-128", action="store_true", help="Use matched 128 and adaptive runs")
    args = p.parse_args()
    rows = [json.loads(l) for l in args.input.read_text().splitlines()]
    bots = ("auto",) if args.adaptive else ("128", "auto") if args.adaptive_vs_128 else BOTS
    doc = {k: report(rows, strict=k == "strict", repeats=args.repeats, prior=args.prior, bots=bots)
           for k in ("strict", "raw")}
    data = json.dumps(doc, indent=2)
    print(data)
    if args.out:
        args.out.write_text(data+"\n", encoding="utf-8")
