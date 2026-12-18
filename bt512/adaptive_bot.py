"""Single-seat public Apex search controlled by KATA_MS (default 250 ms).

Use a main guard when creating an isolated Bot. For an arena that shares one
GPU across many live seats use KATA_GUARD=0 and set KATA_BATCH explicitly.
"""
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.isolated_search import IsolatedSeat
from runtime.kata_search import SearchConfig, SearchEngine, SearchSeat


def flag(key, default):
    value = os.environ.get(key, default)
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1")
    return value == "1"


DEVICE = os.environ.get("KATA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
BATCH = int(os.environ.get("KATA_BATCH", "1"))
GUARD = flag("KATA_GUARD", "1" if BATCH == 1 else "0")
WORKERS = int(os.environ.get("KATA_SIM_WORKERS", "2" if BATCH == 1 else "1"))
THREADS = int(os.environ.get("KATA_THREADS", "1" if DEVICE.startswith("cuda") else "4"))
BF16 = flag("KATA_BF16", "0")
if BATCH < 1 or (GUARD and BATCH != 1) or THREADS < 1:
    raise ValueError("Use positive counts and one isolated seat per host")
if DEVICE.startswith("cuda") and BF16:
    raise ValueError("KATA_BF16 controls CPU inference only")
CONFIG = SearchConfig.adaptive(time_ms=float(os.environ.get("KATA_MS", "250")),
                               fast_fp16=DEVICE.startswith("cuda"))

if GUARD:
    class Bot(IsolatedSeat):
        def __init__(self):
            super().__init__(CONFIG, device=DEVICE, threads=THREADS,
                             sim_workers=WORKERS, fast_bf16=BF16)
else:
    ENGINE = SearchEngine(CONFIG, device=DEVICE, batch=BATCH, sim_workers=WORKERS,
                          fast_bf16=BF16)

    class Bot(SearchSeat):
        def __init__(self):
            super().__init__(ENGINE)
