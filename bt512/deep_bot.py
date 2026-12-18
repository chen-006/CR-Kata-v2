"""Timed three-layer public bot. Select the mode before loading the module."""
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.kata_search import SearchConfig, SearchEngine, SearchSeat

BUDGET = int(os.environ.get("KATA_EVALS", "128"))
MODE = os.environ.get("KATA_SEARCH", "apex")
if BUDGET not in (64, 128) or MODE not in ("apex", "compact"):
    raise ValueError("Choose KATA_EVALS=64 or 128 and KATA_SEARCH=apex or compact")
DEVICE = os.environ.get("KATA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
WORKERS = int(os.environ.get("KATA_SIM_WORKERS", "1"))
BATCH = int(os.environ.get("KATA_BATCH", "1"))
GUARD = os.environ.get("KATA_GUARD", "0")
if GUARD not in ("0", "1") or GUARD == "1" and BATCH != 1:
    raise ValueError("Use KATA_GUARD=0 for shared inference, or 1 for one isolated seat")
CONFIG = SearchConfig(
    evals=BUDGET, deep=True, q_filter=MODE == "compact", compact_replies=MODE == "compact",
    fast_fp16=DEVICE.startswith("cuda"),
    time_ms=float(os.environ.get("KATA_MS", "215" if MODE == "apex" else "170")))

if GUARD == "1":
    from runtime.isolated_search import IsolatedSeat

    class Bot(IsolatedSeat):
        def __init__(self):
            super().__init__(CONFIG, device=DEVICE, sim_workers=WORKERS,
                             threads=int(os.environ.get("KATA_THREADS", "1")),
                             fast_bf16=os.environ.get("KATA_BF16", "0") == "1")
else:
    ENGINE = SearchEngine(CONFIG, device=DEVICE, batch=BATCH, sim_workers=WORKERS)

    class Bot(SearchSeat):
        def __init__(self):
            super().__init__(ENGINE)
