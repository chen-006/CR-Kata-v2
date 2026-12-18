"""Optional single-seat process boundary for a host that owns the clock.

Create the worker before the match. Late outputs cannot change the public
replica: only a move acknowledged by the host is committed on the next turn.
"""
from __future__ import annotations

import multiprocessing as mp
from queue import Empty
import time

from .apex18m_decision import _public
from .apex18m_torch import init_seat_rng
from .kata_search import PublicBot, SearchConfig

_WAIT = (0, 0)


class _PendingTree:
    """Search normally but defer action submission until the next input."""

    def __init__(self, tree):
        self.tree = tree

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def commit(self, slot, pos):
        # SearchSeat normally commits before returning. The worker cannot yet
        # know whether its reply will reach the host before the deadline.
        return self.tree.ready

    def acknowledge(self, played, proposed):
        if played != _WAIT:
            if played != proposed and not (isinstance(proposed, set) and played in proposed):
                raise RuntimeError("Host acknowledged a different action")
            self.tree.commit(*played)


def _result(seat, move):
    return (move, seat.last_evals, seat.reason, seat.last_depth, seat.last_fast,
            seat.last_roots, seat.last_waves, seat.last_policy, seat.stop_reason)


def _worker(requests, responses, config, threads, engine_options):
    import torch
    from .kata_search import SearchEngine

    serial = 0
    try:
        torch.set_num_threads(threads)
        with SearchEngine(config, batch=1, **engine_options) as engine:
            seat = engine.new_seat(side=0, seed=0)
            try:
                if seat.tree:
                    seat.tree = _PendingTree(seat.tree)
                responses.put((0, "ready", engine.device))
                submitted = set()

                def checkpoint(move):
                    submitted.add(move)
                    responses.put((serial, "checkpoint", _result(seat, move)))

                if config.evals is None:
                    seat._progress = checkpoint
                while True:
                    message = requests.get()
                    if message is None:
                        break
                    serial, op, args = message
                    if op == "reset":
                        seat.reset(side=args[0], seed=args[1])
                        submitted.clear()
                        responses.put((serial, "reset", True))
                        continue
                    words, effects, cap, deadline, played = args
                    if seat.tree:
                        seat.tree.acknowledge(played, submitted)
                    submitted.clear()
                    remaining = (deadline - time.monotonic_ns()) / 1.e6
                    # Process every public packet in order, including packets
                    # already past their deadline, to keep the public history.
                    move = seat.decide(words, effects, evals=cap if remaining > 0 else 0,
                                       time_ms=min(config.time_ms, max(.001, remaining)))
                    submitted.add(move)
                    responses.put((serial, "move", _result(seat, move)))
            finally:
                seat.close()
    except Exception as exc:
        responses.put((serial, "error", f"{type(exc).__name__}: {exc}"))


class IsolatedSeat(PublicBot):
    """Single, sequential public seat backed by a dedicated spawned process.

    Call reset before every game. To include observation time, pass the result
    of time.monotonic_ns() taken before extracting the packet as started_ns.
    The parent stops waiting by 220 ms and, in adaptive mode, uses the latest
    completed checkpoint if the final reply is late. Scheduling delays in
    the host itself remain outside our control.
    """

    def __init__(self, config=SearchConfig(), *, threads=1, device=None, graph=True,
                 fast_bf16=False, sim_workers=1, startup_seconds=120.):
        if type(threads) is not int or threads < 1 or not 0 < startup_seconds < float("inf"):
            raise ValueError("Invalid thread count or startup timeout")
        self.config = config
        self.startup_seconds = startup_seconds
        self._serial = 0
        self._closed = False
        self._last_tick = None
        self._played = _WAIT
        self.reason, self.last_evals = "uninitialized", 0
        ctx = mp.get_context("spawn")
        # The input queue's feeder thread copies data into the OS pipe.
        # A stalled GPU worker must not block the caller writing a large packet.
        self._requests = ctx.Queue()
        self._responses = ctx.Queue()
        options = dict(device=device, graph=graph, fast_bf16=fast_bf16, sim_workers=sim_workers)
        self._process = ctx.Process(target=_worker, daemon=True, name="Kata-seat",
                                    args=(self._requests, self._responses, config, threads, options))
        try:
            self._process.start()
            self.device = self._receive("ready", self._startup_deadline())
        except BaseException:
            self.close()
            raise

    def _startup_deadline(self):
        return time.monotonic_ns() + int(self.startup_seconds * 1.e9)

    def _receive(self, event, deadline):
        saved = None
        while True:
            remaining = (deadline - time.monotonic_ns()) / 1.e9
            if remaining <= 0:
                if event == "move":
                    return saved
                raise TimeoutError(f"Timed out waiting for {event}")
            try:
                serial, kind, data = self._responses.get(timeout=min(.05, remaining))
            except Empty:
                if not self._process.is_alive():
                    raise RuntimeError("Search worker exited unexpectedly")
                continue
            if kind == "error":
                raise RuntimeError(data)
            if serial < self._serial:
                continue  # A previous turn already returned WAIT.
            if serial != self._serial or (kind != event and not (event == "move" and kind == "checkpoint")):
                raise RuntimeError("Search worker response out of sequence")
            if event == "move" and time.monotonic_ns() >= deadline:
                return saved
            if kind == "checkpoint":
                saved = (*data[:2], "host_checkpoint", *data[3:-1], "host_deadline")
                continue
            return data

    def _send(self, op, args):
        if self._closed or not self._process.is_alive():
            raise RuntimeError("Search worker is unavailable")
        self._serial += 1
        self._requests.put_nowait((self._serial, op, args))

    def reset(self, *, side, seed, deck=None):
        side = {"blue": 0, "red": 1}.get(side, side)
        init_seat_rng(seed, side)  # Validate before sending. No hidden deck is forwarded.
        self._last_tick = None
        self._send("reset", (int(side), int(seed)))
        self._receive("reset", self._startup_deadline())
        self._last_tick = -1
        self._played = _WAIT
        self.reason, self.last_evals = "reset", 0
        self.last_fast = self.last_depth = 0
        self.last_roots = self.last_waves = self.last_policy = 0
        self.stop_reason = ""

    def decide(self, words, effects, *, evals=None, time_ms=None, started_ns=None):
        now = time.monotonic_ns()
        if started_ns is None:
            started_ns = now
        if type(started_ns) is not int or not 0 <= started_ns <= now:
            raise ValueError("Use time.monotonic_ns() from the start of this turn")
        cfg = self.config
        if evals is not None or time_ms is not None:
            cfg = cfg.limited(evals, time_ms)
        budget = .96*cfg.time_ms if cfg.evals is None else cfg.time_ms
        deadline = started_ns + int(min(220., budget)*1.e6)
        _public(words, effects)
        tick = int(words[177])
        if self._last_tick is None or tick <= self._last_tick:
            raise ValueError("Call reset before a game and decide once per tick in order")
        self._send("move", (words.copy(), effects.copy(), cfg.evals, deadline, self._played))
        self._last_tick = tick
        self._played = _WAIT
        self.reason, self.last_evals = "host_timeout", 0
        self.last_fast = self.last_depth = 0
        self.last_roots = self.last_waves = self.last_policy = 0
        self.stop_reason = "host_deadline"
        response = self._receive("move", deadline)
        if response is not None:
            (self._played, self.last_evals, self.reason, self.last_depth, self.last_fast,
             self.last_roots, self.last_waves, self.last_policy, self.stop_reason) = response
        return self._played

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._process.pid is not None:
            if self._process.is_alive():
                self._requests.put_nowait(None)
                self._process.join(timeout=3.)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()
            self._process.close()
        for queue in (self._requests, self._responses):
            queue.cancel_join_thread()
            queue.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
