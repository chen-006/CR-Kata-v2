"""Fetch the two published actors, matching auxiliary heads and V4 tables for search."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
BASE = "https://github.com/chen-006/CR-Kata-v2/releases/download/"
FILES = {
    "enhanced_actor.npz": ("v1.2.0", "481a3f3a082368352cbbbbb829aeac351ab31f3057e95e0b6b1c6e5506adfb64"),
    "actor_u008100.npz": ("v1.1.0", "f6cdb92923ff4c8d8013bd33b068d7bab02b3f059f8dff25cedc08b87f3b539e"),
    "aux_heads_u008100.npz": ("v1.1.0", "45ccf4bc1cc3cd9eb592af1fd4420db6cdf584e7f04ffad1ec4526b2a3a551c6"),
    "static_tab_v4.npy": ("v1.2.0", "c98bb7b8eebee99e1c7691fd7db63c490035fd8eb1d655ba9a81b118f658848b"),
    "card_desc_v4.npy": ("v1.2.0", "26935ca71c60366aa4ea5006f60ead63a61a09ca7c715281bc5e5994d16082a5"),
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def fetch(target, verify_only=False):
    name = target.name
    tag, expected = FILES[name]
    if target.exists() and digest(target) == expected:
        print("OK", tag, name)
        return
    if verify_only:
        raise ValueError(f"Missing or mismatched file: {target}")
    if target.exists():
        raise FileExistsError(f"Unexpected SHA-256 for {target}. Move the existing file aside first.")
    url = f"{BASE}{tag}/{name}"
    print("Downloading", url, flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with urlopen(url, timeout=90) as source, part.open("wb") as dest:
            shutil.copyfileobj(source, dest, length=1 << 20)
        if digest(part) != expected:
            raise ValueError(f"Download failed SHA-256 verification for {name}")
        os.replace(part, target)
        print("OK", tag, name)
    finally:
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check files offline")
    args = parser.parse_args()
    for file in FILES:
        fetch(WEIGHTS / file, args.verify_only)
