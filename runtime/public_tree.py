"""Independent CRSim lookahead. Takes one player's public words, never a game handle."""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import weakref

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "sim/build"
I, P = C.c_int32, C.c_void_p


class PublicTables:
    """Immutable and safe to share across independent searches."""

    def __init__(self, lib_path=None):
        binary = BUILD / ("libcrsearch.dll" if sys.platform == "win32" else "libcrsearch.so")
        self.binary = Path(lib_path or binary)
        if not self.binary.is_file():
            raise FileNotFoundError("Run python scripts/build_search.py before enabling lookahead")
        lib = self.lib = C.CDLL(str(self.binary.resolve()))

        def bind(name, result, *args):
            fn = getattr(lib, "crsearch_" + name)
            fn.restype, fn.argtypes = result, args
            setattr(lib, name, fn)

        bind("tables", P, C.c_char_p, P, P, P)
        bind("tables_free", None, P)
        bind("create", P, P)
        bind("free", None, P)
        if hasattr(lib, "crsearch_workers"):
            bind("workers", I, P, I)
        bind("observe", I, P, P, I, P)
        bind("commit", I, P, I, I)
        bind("snapshot", I, P, P)
        bind("revealed", I, P)
        bind("expand_v3", I, P, I, P, P, P, I, P, P, I)
        if hasattr(lib, "crsearch_beam"):
            bind("beam", I, P, I, P, I, I, P, P, P, I)

        raw = (HERE / "card_vocab_v4.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "c30956819a223ae441b1675872e3e7b0587479f8d957962fb37b90e9ee583ce0":
            raise ValueError("Unexpected card vocabulary")
        v = json.loads(raw)
        table = BUILD / "tables_17.456.261210.bin"
        if hashlib.sha256(table.read_bytes()).hexdigest() != v["bin_sha256"]:
            raise ValueError("Unexpected simulation tables")
        self.ptr = lib.tables(str(table).encode(), (I * 256)(*v["v2_card_to_table_card"]),
                              (I * 35)(*v["v2_ability_to_table"]), (I * 4)(*v["v2_tower_to_support"]))
        if not self.ptr:
            raise RuntimeError("Failed to open search tables")
        weakref.finalize(self, lib.tables_free, self.ptr)


class PublicTree:
    def __init__(self, tables, workers=1):
        if type(workers) is not int or not 1 <= workers <= 8:
            raise ValueError("Expected 1..8 simulation workers")
        self.tables = tables
        self.lib = tables.lib
        self.ptr = self.lib.create(tables.ptr)
        if not self.ptr:
            raise MemoryError("Failed to allocate lookahead engine")
        self._release = weakref.finalize(self, self.lib.free, self.ptr)
        if workers > 1:
            if not hasattr(self.lib, "crsearch_workers"):
                raise RuntimeError("Rebuild libcrsearch to enable concurrent simulations")
            if self.lib.workers(self.ptr, workers):
                raise MemoryError("Failed to allocate extra simulation workers")
        self.stats = np.zeros(4, np.int32)
        self.ready = False
        self._reset = -1

    def close(self):
        self.ready = False
        self._reset = -1
        self._release()
        self.ptr = None

    def reset(self, side):
        if not self.ptr:
            raise RuntimeError("This search tree was closed")
        if side not in (0, 1):
            raise ValueError("Expected a seat index")
        self._reset = int(side)
        self.ready = False
        self.stats.fill(0)

    def observe(self, w):
        if not self.ready and self._reset < 0:
            return False
        if (not isinstance(w, np.ndarray) or w.shape != (3712,) or w.dtype != np.uint32
                or not w.flags.c_contiguous
                or w[88:104].any() or w[3200:].any() or (w[368:384] != 0xffffffff).any()
                or int(w[176]) & (1 << 18) or int(w[178]) & (1 << 16)
                or ((int(w[178]) >> 8) & 255, (int(w[178]) >> 4) & 3) != (60, 1)):
            raise ValueError("Expected a contiguous V4 public observation")
        # No complete history at a mid-game reset. Fail closed instead of
        # playing a long, unobserved prefix on the decision thread.
        old_tick = int(self.stats[3])
        if (self._reset >= 0 and int(w[177]) != 0) or int(w[177]) - old_tick > 60:
            self.ready, self._reset = False, -1
            return False
        self.ready = self.lib.observe(self.ptr, w.ctypes.data, self._reset, self.stats.ctypes.data) == 0
        self._reset = -1
        return self.ready

    def commit(self, option, tile):
        if self.ready and option:
            self.ready = self.lib.commit(self.ptr, option, tile) == 0
        return self.ready

    def snapshot(self):
        w = np.zeros(3712, np.uint32)
        if not self.ready or self.lib.snapshot(self.ptr, w.ctypes.data):
            raise RuntimeError("No valid public position")
        return w

    @property
    def all_revealed(self):
        return self.ready and bool(self.lib.revealed(self.ptr))

    def beam(self, ids, actions=None, *, start=False, enemy=False, max_us=0, with_policy=False):
        """Start, inspect, or advance one cached position per unique root ID.

        Omitting actions requests a policy packet. A step always returns
        values from our side, including terminal codes. Only the completed
        prefix is returned when the simulator reaches its time allowance.
        """
        if not self.ready or not hasattr(self.lib, "beam"):
            raise RuntimeError("Need a live public tree and the beam search library")
        ids = np.asarray(ids, np.int32)
        if ids.ndim != 1 or not 1 <= len(ids) <= 128:
            raise ValueError("Expected 1..128 node IDs")
        if enemy and (start or not self.all_revealed):
            raise ValueError("Cannot use the opponent's policy before all eight reveals")
        n = len(ids)
        rows = np.zeros((n, 4), np.int32)
        rows[:, 0] = ids
        mode = 0 if start else 1 if actions is None else 2
        if mode != 1:
            if np.shape(actions) != (n, 3):
                raise ValueError("Expected (option, tile, ticks) for every node")
            rows[:, 1:] = actions
        words = np.zeros((n, 3712), np.uint32)
        status = np.full(n, -1, np.int32)
        oracle = np.zeros((n, 4, 576, 4), np.uint32) if mode == 1 or with_policy else None
        count = self.lib.beam(self.ptr, n, rows.ctypes.data, mode, int(enemy),
                              words.ctypes.data, oracle.ctypes.data if oracle is not None else None,
                              status.ctypes.data, max_us)
        if count < 0:
            raise ValueError("Invalid beam step or duplicate node")
        return words[:count], status[:count], oracle[:count] if oracle is not None else None

    def expand(self, actions, max_us=0, *, forecast=False, responses=None, self_followup=False):
        """Simulate (one-based option or WAIT=0, tile, ticks) rows.

        Status -1=invalid, 0=open, 1/2/3=W/L/D. A forecast returns an action
        packet for the responding seat. The final packet is always our own.
        """
        if not self.ready:
            raise RuntimeError("No valid public position")
        if (forecast or responses is not None) and not self_followup and not self.all_revealed:
            raise ValueError("Cannot evaluate a reply until all eight cards have been revealed")
        choices = np.ascontiguousarray(actions, dtype=np.int32)
        if choices.ndim != 2:
            raise ValueError("Expected an action matrix")
        n = len(choices)
        if choices.shape != (n, 3) or n < 1 or n > 4096:
            raise ValueError("Invalid action batch")
        w = np.zeros((n, 3712), np.uint32)
        status = np.full(n, -1, np.int32)
        if forecast and responses is not None:
            raise ValueError("Choose either forecast or response expansion")
        if responses is not None:
            responses = np.ascontiguousarray(responses, dtype=np.int32)
            if responses.shape != choices.shape:
                raise ValueError("Mismatched reply batch")
        oracle = np.zeros((n, 4, 576, 4), np.uint32) if forecast else None
        count = self.lib.expand_v3(self.ptr, n, choices.ctypes.data, w.ctypes.data,
                                   status.ctypes.data, max_us, oracle.ctypes.data if forecast else None,
                                   responses.ctypes.data if responses is not None else None,
                                   int(self_followup))
        if count < 0:
            raise RuntimeError("Lookahead failed")
        if forecast:
            return w[:count], status[:count], oracle[:count]
        return w[:count], status[:count]
