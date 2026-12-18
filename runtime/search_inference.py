"""Public actor and value inference with optional fixed-shape CUDA graphs."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, TimeoutError
import json
from threading import Condition, Thread
from time import monotonic
from pathlib import Path

import numpy as np
import torch

from .apex18m_decision import Settings
from .apex18m_torch import Apex18MActor, decode_value, sha256_file

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def baseline():
    meta = json.loads((WEIGHTS / "decision.json").read_bytes())
    path = WEIGHTS / meta["actor"]
    settings = Settings(**meta["settings"])
    if settings.encode() != meta["mode"] or sha256_file(path) != meta["npz_sha256"]:
        raise ValueError("Baseline checksum or setting code mismatch")
    return path, settings


def load_value(device, *, fast=False, fast_bf16=False, fast_fp16=False):
    return Apex18MActor(WEIGHTS / "actor_u008100.npz", device=device,
                        aux_heads=WEIGHTS / "aux_heads_u008100.npz",
                        fast_bf16=fast_bf16, fast_fp16=fast_fp16,
                        compensated_bf16=False if fast else None)


class Forward:
    """Each row is independent. The fixed-size staging buffers belong to one worker."""
    def __init__(self, model, batch=0, *, value=False):
        self.model, self.batch, self.value = model, batch, value
        self.graph = None
        if batch and model.device.type != "cuda":
            raise ValueError("CUDA graphs require a CUDA device")
        if value and not model.has_value_head:
            raise ValueError("The leaf model must have its own compatible value head")

    def _forward(self, u, o):
        out = self.model.forward_tensors(u, o)
        return (out,) if self.value else out

    def _capture(self, w, e):
        dev = self.model.device
        self.u = torch.zeros((self.batch, 3712), dtype=torch.int32, device=dev)
        self.host_u = torch.empty_like(self.u, device="cpu", pin_memory=True)
        self.host_u[:] = torch.from_numpy(w[:1].view(np.int32))
        self.u.copy_(self.host_u)
        self.o = None
        if not self.value:
            self.o = torch.zeros((self.batch, 4 * 576 * 4), dtype=torch.int32, device=dev)
            self.host_o = torch.empty_like(self.o, device="cpu", pin_memory=True)
            self.host_o[:] = torch.from_numpy(e[:1].view(np.int32).reshape(1, -1))
            self.o.copy_(self.host_o)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(4):
                outputs = self._forward(self.u, self.o)
        torch.cuda.current_stream(dev).wait_stream(stream)
        self.host_outputs = tuple(torch.empty_like(x, device="cpu", pin_memory=True)
                                  for x in outputs)
        self.done = torch.cuda.Event(blocking=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.u.copy_(self.host_u, non_blocking=True)
            if self.o is not None:
                self.o.copy_(self.host_o, non_blocking=True)
            self.outputs = self._forward(self.u, self.o)
            for dst, src in zip(self.host_outputs, self.outputs):
                dst.copy_(src, non_blocking=True)

    @torch.inference_mode()
    def __call__(self, w, e=None):
        w = np.ascontiguousarray(w, dtype=np.uint32)
        if w.ndim != 2 or w.shape[1] != 3712 or len(w) < 1:
            raise ValueError("Expected a batch of V4 words")
        if not self.value:
            if e is None or e.shape != (len(w), 4, 576, 4):
                raise ValueError("Root policy requires EffectOracle")
            e = np.ascontiguousarray(e, dtype=np.uint32)
        if not self.batch:
            if not self.value:
                return self.model.forward_batch(w, e)
            u = torch.from_numpy(w.view(np.int32)).to(self.model.device)
            return decode_value(self.model.forward_tensors(u, None).cpu().numpy())[0]
        if self.graph is None:
            self._capture(w, e)
        parts = []
        for start in range(0, len(w), self.batch):
            n = min(len(w) - start, self.batch)
            self.host_u[:n].copy_(torch.from_numpy(w[start:start+n].view(np.int32)))
            if self.o is not None:
                self.host_o[:n].copy_(torch.from_numpy(e[start:start+n].view(np.int32).reshape(n, -1)))
            self.graph.replay()
            self.done.record(torch.cuda.current_stream(self.model.device))
            self.done.synchronize()
            # The pinned buffers will be reused on the next graph replay.
            parts.append(tuple(a[:n].numpy().copy() for a in self.host_outputs))
        out = parts[0] if len(parts) == 1 else tuple(np.concatenate(x) for x in zip(*parts))
        return decode_value(out[0])[0] if self.value else out


class GraphBuckets:
    """Pre-warmed graph widths for narrow replies and wide value batches."""

    def __init__(self, model, sizes, *, value=False):
        self.model = model
        self.graphs = [Forward(model, n, value=value) for n in sorted(set(sizes))]

    def warm(self, words, effects=None):
        for graph in self.graphs:
            graph(words, effects)

    def __call__(self, words, effects=None):
        for graph in self.graphs:
            if graph.batch >= len(words):
                return graph(words, effects)
        return self.graphs[-1](words, effects)


class NetworkQueue:
    """Serialise graph replays and coalesce simultaneous calls from independent games.

    Deadlines are local to each request. A delayed GPU call cannot use buffers
    already returned to the match engine or advance a seat's RNG.
    """
    def __init__(self, actor, value=None, *, width=1, value_width=8, wait_ms=0.):
        self.actor = actor
        self.value = value
        self.width = width
        self.value_width = value_width
        self.cpu_threads = torch.get_num_threads() if actor.model.device.type == "cpu" else None
        self.wait = wait_ms * .001
        self._ready = Condition()
        self._closed = False
        self._queues = deque(), deque()
        self._thread = Thread(target=self._run, daemon=True, name="Kata-inference")
        self._thread.start()

    def close(self):
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()

    def request(self, w, e, seconds):
        if seconds <= 0:
            return None
        start = monotonic()
        result = Future()
        with self._ready:
            if self._closed:
                raise RuntimeError("Inference queue is closed")
            self._queues[e is None].append((start, result, w, e))
            self._ready.notify()
        try:
            return result.result(timeout=max(0., seconds - (monotonic()-start)))
        except TimeoutError:
            result.cancel()
            return None

    def _next_batch(self):
        # Keep actor and value rows in separate FIFOs. The oldest pending
        # request chooses the network, then other rows can fill that batch
        # even if there was an intervening request for the other network.
        with self._ready:
            actors, values = self._queues
            while not actors and not values:
                if self._closed:
                    return None
                self._ready.wait()
            leaves = bool(values) and (not actors or values[0][0] < actors[0][0])
            queue, other = self._queues[leaves], self._queues[not leaves]
            available = self.value_width if leaves else self.width
            until = queue[0][0] + self.wait
            jobs = []
            while available > 0:
                if not queue:
                    left = until-monotonic()
                    if other or left <= 0. or self._closed or not jobs:
                        break
                    self._ready.wait(timeout=left)
                    continue
                _, result, w, e = queue[0]
                if result.cancelled():
                    queue.popleft()
                    continue
                if jobs and len(w) > available:
                    break
                queue.popleft()
                jobs.append((result, w, e))
                available -= len(w)
            return jobs

    def _run(self):
        if self.cpu_threads is not None:
            # OpenMP thread counts can be local to the calling native thread.
            torch.set_num_threads(self.cpu_threads)
        while True:
            jobs = self._next_batch()
            if jobs is None:
                return
            jobs = [x for x in jobs if x[0].set_running_or_notify_cancel()]
            if not jobs:
                continue
            leaves = jobs[0][2] is None
            try:
                words = jobs[0][1] if len(jobs) == 1 else np.concatenate([x[1] for x in jobs])
                if leaves:
                    output = (self.value(words),)
                else:
                    effects = jobs[0][2] if len(jobs) == 1 else np.concatenate([x[2] for x in jobs])
                    output = self.actor(words, effects)
                offset = 0
                for result, w, _ in jobs:
                    n = len(w)
                    rows = tuple(x[offset:offset+n] for x in output)
                    result.set_result(rows[0] if leaves else rows)
                    offset += n
            except Exception as exc:
                for result, _, _ in jobs:
                    if not result.done():
                        result.set_exception(exc)
