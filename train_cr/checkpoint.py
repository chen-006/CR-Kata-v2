"""Transactional, content-addressed checkpoints + async GCS Replica for CR-Clean."""
from __future__ import annotations

import concurrent.futures
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import RLock

import numpy as np

FORMAT = "cr_clean_checkpoint_v1"
_POOL = "cr_clean_frozen_v1"
_POINTER = "latest.json"
_SHA = re.compile("[0-9a-f]{64}")
_PREFIX_RE = re.compile(r"gs://[a-z0-9][a-z0-9._-]{1,220}(?:/[A-Za-z0-9_.-]{1,64}){0,8}/runs/[A-Za-z0-9_-]{1,64}")
_LOCK = RLock()
_PINS = Counter()
_INVALID = (ValueError, TypeError, OSError, KeyError, IndexError)


def canonical(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf8")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


@lru_cache(maxsize=256)
def _unchanged_digest(path: Path, fingerprint):
    return digest(path)


def _matches(path: Path, size: int, sha: str, fast: bool) -> bool:
    st = path.stat()
    if st.st_size != size:
        return False
    if not fast:
        return digest(path) == sha
    ver = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return _unchanged_digest(path.resolve(), ver) == sha


def _durable(directory: Path):
    if os.name != "nt":
        fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic(path: Path | str, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
        _durable(path.parent)
    finally:
        Path(f.name).unlink(missing_ok=True)


def _file(root: Path, key: str, ext: str) -> Path:
    if not isinstance(key, str) or not _SHA.fullmatch(key):
        raise ValueError("malformed object digest")
    return root / (key + ext)


class _Writer:
    def __init__(self, f):
        self.f, self.sha, self.seen = f, hashlib.sha256(), {}

    def encode(self, x):
        if isinstance(x, dict):
            return ["dict", [[self.encode(k), self.encode(v)] for k, v in x.items()]]
        if isinstance(x, (tuple, list)):
            return [type(x).__name__, [self.encode(v) for v in x]]
        if isinstance(x, bytes):
            return ["bytes", x.hex()]
        if isinstance(x, np.generic):
            x = x.item()
        if x is None or isinstance(x, (str, int, bool, float)):
            return ["scalar", x]
        a = np.asarray(x)
        if a.dtype.kind not in "biuf" or a.dtype.hasobject:
            raise TypeError(f"unsupported value {type(x)} with dtype {a.dtype}")
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError("non-finite snapshot array")
        if not a.flags.c_contiguous or not a.dtype.isnative:
            a = np.array(a, dtype=a.dtype.newbyteorder("<"), order="C")
        raw = memoryview(a.reshape(-1)).cast("B")
        if len(raw) <= 65536:
            key = hashlib.sha256(raw).digest()
            offset = self.seen.get(key)
            if offset is None:
                offset = self.f.tell()
                self.seen[key] = offset
                self.f.write(raw)
                self.sha.update(raw)
        else:
            offset = self.f.tell()
            self.f.write(raw)
            self.sha.update(raw)
        return ["array", [a.dtype.str, list(a.shape), offset]]


def _decode(tree, path: Path, size: int, mapped):
    kind, val = tree
    if kind == "scalar":
        return val
    if kind == "bytes":
        return bytes.fromhex(val)
    if kind == "tuple":
        return tuple(_decode(v, path, size, mapped) for v in val)
    if kind == "list":
        return [_decode(v, path, size, mapped) for v in val]
    if kind == "dict":
        return {_decode(k, path, size, mapped): _decode(v, path, size, mapped) for k, v in val}
    if kind != "array":
        raise ValueError("invalid node")
    typ, shape, offset = val
    d = np.dtype(typ)
    n = math.prod(shape)
    if (d.kind not in "biuf" or not d.isnative or any(type(i) is not int or i < 0 for i in shape)
            or offset < 0 or offset + n * d.itemsize > size):
        raise ValueError("invalid tensor type or extent")
    if not n:
        return np.empty(shape, dtype=d)
    if isinstance(mapped, np.memmap):
        return np.ndarray(shape, dtype=d, buffer=mapped, offset=offset)
    if mapped:
        return np.memmap(path, mode="c", offset=offset, shape=tuple(shape), dtype=d)
    return np.fromfile(path, dtype=d, count=n, offset=offset).reshape(shape)


def _index(root: Path, key: str) -> dict:
    raw = _file(root, key, ".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("index sha256 mismatch")
    obj = json.loads(raw)
    if obj["format"] != FORMAT:
        raise ValueError("wrong checkpoint format")
    return obj


def _pool_put(root: Path, actor: dict, expected: str | None = None):
    if not isinstance(actor, dict) or not actor:
        raise ValueError("empty frozen actor")
    folder = root / "pool"
    folder.mkdir(exist_ok=True)
    chunks, fields, size = [], [], 0
    immutable = expected is not None
    for k in sorted(actor):
        a = np.asarray(actor[k])
        if not isinstance(k, str) or not k or "\0" in k or not a.size or a.dtype != np.dtype("<f4"):
            raise ValueError("invalid frozen actor")
        immutable &= not a.flags.writeable
        if not a.flags.c_contiguous:
            a = a.copy(order="C")
        header = f"{k}\0{a.shape}\0".encode()
        chunks.append((header, a))
        size += len(header)
        fields.append([["scalar", k], ["array", [a.dtype.str, list(a.shape), size]]])
        size += a.nbytes

    def stream(file=None):
        h = hashlib.sha256()
        for header, a in chunks:
            if not np.isfinite(a).all():
                raise ValueError("non-finite frozen actor")
            for part in (header, memoryview(a.reshape(-1)).cast("B")):
                h.update(part)
                if file is not None:
                    file.write(part)
        return h.hexdigest()

    key = expected if immutable else stream()
    if expected is not None and expected != key:
        raise ValueError("league snapshot digest mismatch")
    blob = _file(folder, key, ".bin")
    reuse = blob.exists() and _matches(blob, size, key, fast=True)
    if not reuse:
        tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        try:
            with tmp:
                if stream(tmp) != key:
                    raise ValueError("frozen snapshot changed during save")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, blob)
            if not _matches(blob, size, key, fast=True):
                raise IOError("frozen snapshot write verification failed")
            _durable(folder)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    index = _file(folder, key, ".json")
    raw = canonical(dict(format=_POOL, data=key, size=size, tree=["dict", fields]))
    if not index.exists() or index.read_bytes() != raw:
        if reuse and immutable and stream() != key:
            raise ValueError("refusing to reinterpret committed pool object")
        atomic(index, raw)
    return key, hashlib.sha256(raw).hexdigest()


def _pool_index(root: Path, key: str, checksum: str) -> dict:
    raw = _file(root / "pool", key, ".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("pool index sha256 mismatch")
    rec = json.loads(raw)
    if rec["format"] != _POOL or rec["data"] != key:
        raise ValueError("invalid pool index")
    return rec


def validate_ppg_opt(learner: dict):
    opt = learner.get("ppg_opt")
    if not isinstance(opt, dict) or set(opt) != {"m", "v", "t"}:
        raise ValueError("missing or invalid PPG optimizer")
    step = np.asarray(opt["t"])
    if step.shape or step.dtype != np.int32 or int(step) < 0:
        raise ValueError("invalid PPG clock")
    params = learner["actor"]["p"]
    for name in ("m", "v"):
        group = opt[name]
        if not isinstance(group, dict) or group.keys() != params.keys():
            raise ValueError("invalid PPG moment keys")
        for k, weight in params.items():
            x = np.asarray(group[k])
            if x.shape != np.shape(weight) or x.dtype != np.float32:
                raise ValueError(f"invalid PPG moment {name}/{k}")


def _split(root: Path, state: dict):
    refs = {}

    def freeze(actor, sha=None):
        key, refs_hash = _pool_put(root, actor, sha)
        refs[key] = refs_hash
        return {"pool_sha256": key}

    state = dict(state)
    league = state.get("league", {})
    if "snapshots" in league:
        slots = {oid: dict(s, actor=freeze(s["actor"], s["sha256"]))
                 for oid, s in league["snapshots"].items()}
        state["league"] = dict(league, snapshots=slots)
    learner = state.get("learner", {})
    if "actor" in learner:
        validate_ppg_opt(learner)
        learner = dict(learner)
        for key in ("actor", "critic", "ppg_opt"):
            if key in learner and "t" in learner[key]:
                learner[key] = dict(learner[key], t=np.asarray(learner[key]["t"], np.int32))
        state["learner"] = learner
    return state, refs


def _join(root: Path, state: dict, refs: dict, mapped: bool):
    loaded = {}

    def thaw(ref, expected=None):
        key = ref["pool_sha256"]
        if expected is not None and key != expected:
            raise ValueError("snapshot reference differs from league digest")
        if key not in loaded:
            rec = _pool_index(root, key, refs[key])
            blob = _file(root / "pool", key, ".bin")
            mapping = np.memmap(blob, mode="r", dtype=np.uint8) if mapped else False
            loaded[key] = _decode(rec["tree"], blob, rec["size"], mapping)
        return dict(loaded[key])

    for s in state.get("league", {}).get("snapshots", {}).values():
        s["actor"] = thaw(s["actor"], s["sha256"])
    if set(loaded) != set(refs):
        raise ValueError("unreferenced frozen objects")
    return state


def _verified(root: Path, key: str, *, fast: bool = False):
    index = _index(root, key)
    blob = _file(root, index["data"], ".bin")
    if not _matches(blob, index["size"], index["data"], fast):
        raise ValueError("checkpoint data mismatch")
    for sha, checksum in index.get("pool", {}).items():
        obj = _pool_index(root, sha, checksum)
        if not _matches(_file(root / "pool", sha, ".bin"), obj["size"], sha, fast):
            raise ValueError(f"pool data mismatch {sha}")
    return index, blob


def _paths(root: Path, key: str, record: dict):
    yield _file(root, key, ".json")
    yield _file(root, record["data"], ".bin")
    for sha in record.get("pool", {}):
        yield _file(root / "pool", sha, ".json")
        yield _file(root / "pool", sha, ".bin")


def _collect(root: Path, keep):
    keep = set(keep)
    for directory in (root, root / "pool"):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if (path.suffix in (".bin", ".json") and _SHA.fullmatch(path.stem)
                    and path not in keep and path not in _PINS and path.is_file()):
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    if os.name != "nt":
                        raise


def _strip_tunable(cfg):
    if not isinstance(cfg, dict):
        return cfg
    out = dict(cfg)
    for k in ("deck_pool", "sharp_frac", "adaptive_decks", "total_frames", "macro_ticks", "lr_scale"):
        out.pop(k, None)
    if isinstance(out.get("model"), dict):
        m = dict(out["model"])
        m.pop("cap_tile", None)
        out["model"] = m
    return out


def save(root: Path | str, state: dict, *, update: int, hashes: dict, config: dict, summary: dict) -> dict:
    with _LOCK:
        return _save(Path(root).resolve(), state, int(update), hashes, config, summary)


def _save(root: Path, state: dict, update: int, hashes: dict, config: dict, summary: dict) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    previous = None
    keep = set()
    head = root / _POINTER
    if head.exists():
        for candidate in json.loads(head.read_bytes())["versions"]:
            try:
                old, _ = _verified(root, candidate, fast=True)
            except _INVALID:
                continue
            if old["hashes"] != hashes or _strip_tunable(old["config"]) != _strip_tunable(json.loads(canonical(config))):
                raise ValueError("snapshot configuration changed")
            if update < old["update"]:
                raise ValueError("refusing to roll back a committed update")
            previous = candidate
            keep.update(_paths(root, previous, old))
            del old
            break
    state, refs = _split(root, state)
    f = tempfile.NamedTemporaryFile(dir=root, delete=False)
    try:
        with f:
            writer = _Writer(f)
            tree = writer.encode(state)
            f.flush()
            os.fsync(f.fileno())
            size, data = f.tell(), writer.sha.hexdigest()
        blob = _file(root, data, ".bin")
        if not blob.exists() or not _matches(blob, size, data, fast=True):
            os.replace(f.name, blob)
        if not _matches(blob, size, data, fast=True):
            raise IOError("snapshot write verification failed")
        record = dict(format=FORMAT, update=update, hashes=hashes, config=config, summary=summary,
                      data=data, size=size, tree=tree, pool=refs, restart="new-games")
        raw = canonical(record)
        key = hashlib.sha256(raw).hexdigest()
        atomic(_file(root, key, ".json"), raw)
        if previous == key:
            pointer = json.loads(head.read_bytes())
            if pointer["versions"][0] == key:
                return pointer
        versions = [key] + ([previous] if previous and previous != key else [])
        pointer = dict(format=FORMAT, versions=versions, update=update)
        atomic(head, canonical(pointer))
        keep.update(_paths(root, key, record))
        _collect(root, keep)
        return pointer
    finally:
        Path(f.name).unlink(missing_ok=True)


def load(root: Path | str, *, hashes=None, config=None, mapped: bool = False, verify_only: bool = False):
    root = Path(root)
    pointer = json.loads((root / _POINTER).read_bytes())
    if pointer["format"] != FORMAT or not 1 <= len(pointer["versions"]) <= 2:
        raise ValueError("malformed snapshot pointer")
    errors = []
    for key in pointer["versions"]:
        try:
            obj, blob = _verified(root, key)
            if hashes is not None and obj["hashes"] != hashes:
                raise ValueError("simulator or data schema changed")
            if config is not None and _strip_tunable(obj["config"]) != _strip_tunable(json.loads(canonical(config))):
                raise ValueError("training configuration changed")
            state = None if verify_only else _decode(obj["tree"], blob, obj["size"], mapped)
            if obj.get("pool") and not verify_only:
                state = _join(root, state, obj["pool"], mapped)
            if isinstance(state, dict) and "actor" in state.get("learner", {}):
                validate_ppg_opt(state["learner"])
            return state, {k: v for k, v in obj.items() if k != "tree"} | dict(key=key, rejected=errors)
        except _INVALID as exc:
            errors.append(f"{key} {exc}")
    raise ValueError(f"no complete checkpoint {errors}")


class Replica:
    """Async single-worker GCS uploader with VPC direct mode and atomic pointer commit."""

    def __init__(self, root: Path | str, prefix: str):
        if not _PREFIX_RE.fullmatch(prefix):
            raise ValueError(f"unexpected snapshot prefix {prefix!r}")
        self.root, self.prefix = Path(root).resolve(), prefix
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.actor_pending = None
        self.uploaded = set()
        self.receipts = self.root / "replica.json"
        if self.receipts.exists():
            try:
                prior = json.loads(self.receipts.read_bytes())
                if prior["prefix"] == self.prefix:
                    self.uploaded.update(prior["objects"])
            except _INVALID:
                self.uploaded.clear()

    def copy(self, src: Path | str, dst: str):
        env = dict(
            os.environ,
            CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED="False",
            CLOUDSDK_CORE_DISABLE_PROMPTS="1",
            CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK="1",
        )
        # Proxy settings are inherited from the caller's environment only; none are injected.
        # CR_GCS_DIRECT=1 strips any inherited proxy (e.g. TPU VMs with direct VPC access to GCS).
        if env.get("CR_GCS_DIRECT") == "1":
            env = {k: v for k, v in env.items() if k.upper() not in
                   ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY") and not k.upper().startswith("CLOUDSDK_PROXY_")}
        subprocess.run(["gcloud", "storage", "cp", str(src), str(dst)], check=True, env=env, timeout=1200)

    def _remember(self, objects: set[str]):
        self.uploaded = objects
        atomic(self.receipts, canonical(dict(prefix=self.prefix, objects=sorted(objects))))

    def _push(self, pointer: dict, health: dict | None):
        objects = set()
        for key in reversed(pointer["versions"]):
            record, _ = _verified(self.root, key, fast=True)
            for path in reversed(list(_paths(self.root, key, record))):
                name = path.relative_to(self.root).as_posix()
                if name not in self.uploaded and name not in objects:
                    self.copy(path, self.prefix + "/" + name)
                objects.add(name)
            del record
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            d = Path(directory)
            if health:
                report = d / "health.json"
                report.write_bytes(canonical(health))
                self.copy(report, self.prefix + "/health.json")
            metrics = self.root.parent / "metrics.jsonl"
            if metrics.exists():
                m_snap = d / "metrics.jsonl"
                m_snap.write_bytes(metrics.read_bytes())
                self.copy(m_snap, self.prefix + "/metrics.jsonl")
            ptr = d / _POINTER
            ptr.write_bytes(canonical(pointer))
            self.copy(ptr, self.prefix + "/" + _POINTER)
        self._remember(objects)

    def _push_actor(self, npz_path: Path, sidecar_path: Path):
        self.copy(npz_path, self.prefix + "/pure_actor/" + npz_path.name)
        if sidecar_path.exists():
            self.copy(sidecar_path, self.prefix + "/pure_actor/" + sidecar_path.name)

    def submit_actor(self, npz_path: Path | str, sidecar_path: Path | str):
        if self.actor_pending is not None:
            self.actor_pending.result()
        self.actor_pending = self.worker.submit(self._push_actor, Path(npz_path), Path(sidecar_path))

    def _upload(self, pointer: dict, health: dict | None, paths: set[Path]):
        try:
            self._push(pointer, health)
        finally:
            with _LOCK:
                for path in paths:
                    _PINS[path] -= 1
                    if not _PINS[path]:
                        del _PINS[path]

    def submit(self, pointer: dict, health: dict | None = None):
        if self.pending is not None:
            self.pending.result()
        with _LOCK:
            paths = {p for k in pointer["versions"] for p in _paths(self.root, k, _index(self.root, k))}
            self.pending = self.worker.submit(self._upload, pointer, health, paths)
            _PINS.update(paths)

    def restore(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp_s:
            tmp = Path(tmp_s)
            self.copy(self.prefix + "/" + _POINTER, tmp / _POINTER)
            pointer = json.loads((tmp / _POINTER).read_bytes())
            if pointer["format"] != FORMAT or not 1 <= len(pointer["versions"]) <= 2:
                raise ValueError("remote snapshot pointer")
            versions, paths = [], set()

            def fetch(path: Path, sha: str):
                name = path.relative_to(tmp).as_posix()
                if path not in paths:
                    self.copy(self.prefix + "/" + name, path)
                elif digest(path) != sha:
                    raise ValueError("conflicting shared object")

            for key in pointer["versions"]:
                try:
                    idx = _file(tmp, key, ".json")
                    fetch(idx, key)
                    record = _index(tmp, key)
                    fetch(_file(tmp, record["data"], ".bin"), record["data"])
                    if record.get("pool"):
                        (tmp / "pool").mkdir(exist_ok=True)
                    for sha, checksum in record.get("pool", {}).items():
                        fetch(_file(tmp / "pool", sha, ".json"), checksum)
                        _pool_index(tmp, sha, checksum)
                        fetch(_file(tmp / "pool", sha, ".bin"), sha)
                    del record
                    obj, _ = _verified(tmp, key)
                except (*_INVALID, subprocess.SubprocessError):
                    continue
                if not versions:
                    update = obj["update"]
                versions.append(key)
                paths.update(_paths(tmp, key, obj))
                del obj
            if not versions:
                raise IOError("no complete remote snapshot")
            names = {path.relative_to(tmp).as_posix() for path in paths}
            for name in names:
                dst = self.root / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp / name, dst)
            if (self.root / "pool").exists():
                _durable(self.root / "pool")
            atomic(self.root / _POINTER, canonical(dict(format=FORMAT, versions=versions, update=update)))
            self._remember(names)

    def close(self):
        self.worker.shutdown(wait=True)
        if self.actor_pending is not None:
            self.actor_pending.result()
        if self.pending is not None:
            self.pending.result()
            with _LOCK:
                pointer = json.loads((self.root / _POINTER).read_bytes())
                _collect(self.root, (p for k in pointer["versions"]
                                     for p in _paths(self.root, k, _index(self.root, k))))
