"""Average compatible cr_clean_7way_v1 actors in FP64 (checkpoint soup / SWA) and export one actor.

This is how the v1.2.0 base weights were made: the eight exports u = 7500, 8100, 8400, 8700, 9000,
9600, 9900 and 10144 of one run, equal weights, gave enhanced_actor.npz (actor_sha256 ea8dae5f...).

    python -I -B scripts/make_soup.py --out runs/soup/actor_soup.npz --update 99002 \\
        actor_u007500.npz actor_u008100.npz ... actor_u010144.npz [--weights 1 1 ... 1]

Every input is fully verified (manifest, archive SHA-256, payload digest, engine fingerprints) and
must share the profile. Averaging only makes sense for checkpoints of one run (same basin).
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also works under python -I
from sim.crsim_vecenv_v2 import CrSimV2TablesHandle  # noqa: E402
from train_cr.export import export_actor, load_actor  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("actors", nargs="+", type=Path, help="cr_clean_7way_v1 actor .npz files (with .json sidecars)")
    p.add_argument("--out", required=True, type=Path, help="output .npz; the .json manifest is written beside it")
    p.add_argument("--weights", nargs="+", type=float, help="optional non-negative mixing weights (normalised)")
    p.add_argument("--update", required=True, type=int, help="update number recorded in the manifest")
    args = p.parse_args()
    w = np.ones(len(args.actors)) if args.weights is None else np.asarray(args.weights, np.float64)
    if len(w) != len(args.actors) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise SystemExit("--weights needs one finite non-negative weight per actor, not all zero")
    w = w / w.sum()
    acc, profile = {}, None
    with CrSimV2TablesHandle() as tables:
        for path, c in zip(args.actors, w):
            arrays, _, doc = load_actor(path, tables)
            if profile not in (None, doc["profile"]):
                raise SystemExit(f"{path.name}: profile {doc['profile']} != {profile}")
            profile = doc["profile"]
            for k, x in arrays.items():
                acc[k] = acc.get(k, 0.0) + c * x.astype(np.float64)
            print(f"{path.name}: update={doc['update']} weight={c:.6f} actor_sha256={doc['actor_sha256'][:12]}")
        soup = {k: np.ascontiguousarray(x, dtype="<f4") for k, x in acc.items()}
        doc = export_actor(args.out, soup, tables, profile=profile, update=args.update)
        load_actor(args.out, tables, expected_sha256=doc["npz_sha256"])  # read back and re-verify
    print(f"wrote {args.out} npz_sha256={doc['npz_sha256']} actor_sha256={doc['actor_sha256']}")


if __name__ == "__main__":
    main()
