"""Self-verifying training bundles: aux heads, full trainable weights, and AdamW/PPG state.

Three archive formats, each an uncompressed NPZ plus a JSON sidecar of the same stem:

``cr_clean_aux_heads_v1``     the three auxiliary actor heads (public value head included),
                              bound to a pure actor by ``actor_sha256``.
``cr_clean_train_bundle_v1``  every trainable tensor: ``actor/*`` (98 policy + 3 auxiliary
                              heads), ``critic/*`` and ``STATIC_TAB``, plus the learner clocks.
``cr_clean_train_opt_v1``     the AdamW moments and step counters of the actor (PPO), the PPG
                              phase and the critic, bound to a train bundle by ``bundle_sha256``.

Digest conventions match :mod:`train_cr.export`: a group digest is SHA-256 over the raw
little-endian bytes of its arrays in sorted key order; ``npz_sha256`` is over the archive file.
Archives are written with fixed ZIP timestamps, so the same tensors give the same bytes.
Every load checks the format, the exact member set, every shape and dtype, finiteness and every
digest. Nothing is skipped silently.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
from uuid import uuid4
import zipfile

import numpy as np

from .config import DEFAULT_PROFILE, PROFILES, SCHEMA_MAJOR, SCHEMA_MINOR, make_cfg
from .model import AUX_KEYS, actor_shapes

AUX_FORMAT = "cr_clean_aux_heads_v1"
BUNDLE_FORMAT = "cr_clean_train_bundle_v1"
OPT_FORMAT = "cr_clean_train_opt_v1"
TAB = "STATIC_TAB"
TAB_SHAPE = (2048, 64)
VALUE_BINS = 51
VALUE_CENTERS = (-1.5, 1.5, 0.06)  # first, last, step: centers = arange(-25, 26) * 0.06
OPT_GROUPS = ("actor", "ppg", "critic")  # optimizer families inside a train_opt archive
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_ENGINE_KEYS = ("schema_sha256", "crtb_sha256", "static_tab_sha256", "card_desc_sha256")


class _Zeros:
    """Shape-only stand-in for a NumPy Generator (lets init_critic report its layout)."""

    @staticmethod
    def standard_normal(shape):
        return np.zeros(shape, np.float64)


def critic_shapes(cfg) -> dict[str, tuple[int, ...]]:
    from .critic import init_critic
    return {k: tuple(v.shape) for k, v in init_critic(cfg, _Zeros()).items()}


def _layout_sha(shapes: Mapping[str, tuple[int, ...]]) -> str:
    raw = json.dumps({k: list(v) for k, v in shapes.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def group_digest(arrays: Mapping[str, np.ndarray]) -> str:
    d = hashlib.sha256()
    for k in sorted(arrays):
        d.update(memoryview(np.ascontiguousarray(arrays[k])).cast("B"))
    return d.hexdigest()


def file_digest(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _f32(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    x = np.asarray(value)
    if x.dtype != np.float32 or tuple(x.shape) != tuple(shape):
        raise ValueError(f"{name} must be FP32 {shape}, got {x.dtype} {x.shape}")
    x = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite tensor {name}")
    return x


def _i32(name: str, value: Any) -> np.ndarray:
    x = np.asarray(value)
    if x.shape != () or x.dtype.kind not in "iu" or int(x) < 0 or int(x) > np.iinfo(np.int32).max:
        raise ValueError(f"{name} must be a non-negative int32 scalar")
    return np.asarray(int(x), dtype="<i4")


TRAIN_PROFILES = (*PROFILES, "cpu_smoke")  # cpu_smoke bundles exist for tests only


def _spec(profile: str, critic_layers: int):
    if profile not in TRAIN_PROFILES:
        raise ValueError(f"unsupported profile {profile!r}; expected one of {TRAIN_PROFILES}")
    cfg = make_cfg(profile, crit_layers=int(critic_layers))
    return cfg, dict(actor_shapes(cfg, training=True)), critic_shapes(cfg)


def _write(npz: Path, arrays: Mapping[str, np.ndarray], doc: dict) -> dict:
    """Atomically write a deterministic stored-ZIP NPZ and its sorted JSON sidecar."""
    npz = Path(npz)
    if npz.suffix != ".npz":
        raise ValueError("expected a .npz path")
    sidecar = npz.with_suffix(".json")
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_name(f".{npz.name}.{uuid4().hex}.tmp")
    meta = tmp.with_suffix(".json.tmp")
    try:
        with tmp.open("xb") as fp:
            with zipfile.ZipFile(fp, "w", compression=zipfile.ZIP_STORED) as zf:
                for k in sorted(arrays):
                    info = zipfile.ZipInfo(k + ".npy", date_time=_ZIP_TIME)
                    info.compress_type = zipfile.ZIP_STORED
                    info.external_attr = 0o644 << 16
                    with zf.open(info, "w", force_zip64=True) as m:
                        np.lib.format.write_array(m, arrays[k], allow_pickle=False)
            fp.flush()
            os.fsync(fp.fileno())
        doc = dict(doc, npz_sha256=file_digest(tmp))
        with meta.open("x", encoding="utf-8", newline="\n") as fp:
            json.dump(doc, fp, indent=2, sort_keys=True, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, npz)
        os.replace(meta, sidecar)
    finally:
        tmp.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
    return doc


def _member(zf: zipfile.ZipFile, name: str, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    with zf.open(name + ".npy") as m:
        ver = np.lib.format.read_magic(m)
        reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        actual, fortran, dt = reader(m, max_header_size=4096)
        if tuple(actual) != tuple(shape) or fortran or dt.str != dtype:
            raise ValueError(f"invalid NPY member {name}: {dt.str} {actual}, expected {dtype} {shape}")
        nbytes = np.dtype(dtype).itemsize * math.prod(shape)
        data = m.read(nbytes)
        if len(data) != nbytes or m.read(1):
            raise ValueError(f"truncated NPY member {name}")
    x = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if x.dtype.kind == "f" and not np.isfinite(x).all():
        raise ValueError(f"non-finite tensor {name}")
    return x


def _read(npz: Path | str, fmt: str, expected_sha256: str | None):
    npz = Path(npz)
    sidecar = npz.with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(f"missing companion manifest {sidecar}")
    doc = json.loads(sidecar.read_bytes())
    if doc.get("format") != fmt:
        raise ValueError(f"expected {fmt}, got {doc.get('format')!r}")
    sha = file_digest(npz)
    if sha != doc.get("npz_sha256") or (expected_sha256 is not None and sha != expected_sha256):
        raise ValueError(f"{npz.name}: archive SHA-256 mismatch")
    return npz, doc


def _check_members(zf: zipfile.ZipFile, expected: set[str]):
    names = set(zf.namelist())
    want = {k + ".npy" for k in expected}
    if names != want:
        extra, missing = sorted(names - want)[:5], sorted(want - names)[:5]
        raise ValueError(f"unexpected archive members (extra {extra}, missing {missing})")


def _engine_fingerprints(tables) -> dict:
    from .export import _engine
    return _engine(tables)[1]


def _check_engine(doc: dict, tables):
    if tables is None:
        return
    for k, v in _engine_fingerprints(tables).items():
        if doc.get(k) != v:
            raise ValueError(f"engine fingerprint mismatch on {k}")


# --------------------------------------------------------------------------- aux heads

def save_aux_heads(path: Path | str, actor_params: Mapping[str, Any], *, profile: str = DEFAULT_PROFILE,
                   update: int, actor_sha256: str) -> dict:
    """Write the three auxiliary heads of a training actor, bound to its pure-actor digest."""
    _, shapes, _ = _spec(profile, 2)
    pure = {k: _f32(k, actor_params[k], s) for k, s in shapes.items() if k not in AUX_KEYS}
    if group_digest(pure) != actor_sha256:
        raise ValueError("actor_sha256 does not match the supplied policy tensors")
    aux = {k: _f32(k, actor_params[k], shapes[k]) for k in sorted(AUX_KEYS)}
    doc = dict(
        format=AUX_FORMAT, profile=profile, update=int(update), actor_sha256=actor_sha256,
        aux_sha256=group_digest(aux), aux_param_count=int(sum(a.size for a in aux.values())),
        aux_shapes={k: list(v.shape) for k, v in aux.items()},
        value_key="4_heads/aux_val", value_bins=VALUE_BINS, value_centers=list(VALUE_CENTERS),
        value_slice=[0, VALUE_BINS], terminal_wdl_slice=[VALUE_BINS, VALUE_BINS + 3],
        value_input="z_dec[:, 0] (final planner token 0)",
    )
    return _write(Path(path), aux, doc)


def load_aux_heads(path: Path | str, *, expected_sha256: str | None = None, actor_sha256: str | None = None):
    npz, doc = _read(path, AUX_FORMAT, expected_sha256)
    _, shapes, _ = _spec(doc["profile"], 2)
    want = {k: shapes[k] for k in sorted(AUX_KEYS)}
    if doc.get("value_bins") != VALUE_BINS or doc.get("value_centers") != list(VALUE_CENTERS):
        raise ValueError("unexpected value-head geometry")
    if actor_sha256 is not None and doc.get("actor_sha256") != actor_sha256:
        raise ValueError("aux heads belong to a different actor")
    with zipfile.ZipFile(npz) as zf:
        _check_members(zf, set(want))
        aux = {k: _member(zf, k, s, "<f4") for k, s in want.items()}
    if group_digest(aux) != doc["aux_sha256"]:
        raise ValueError("aux payload SHA-256 mismatch")
    return aux, doc


# --------------------------------------------------------------------------- train bundle

def save_train_bundle(path: Path | str, actor: Mapping[str, Any], critic: Mapping[str, Any], tables, *,
                      profile: str = DEFAULT_PROFILE, critic_layers: int = 2, update: int, frames: int,
                      learner_scalars: Mapping[str, Any] | None = None,
                      extra: Mapping[str, Any] | None = None) -> dict:
    """Write every trainable tensor (actor incl. aux heads, critic) plus the engine STATIC_TAB."""
    from .ppo import training_schedule

    cfg, a_shapes, c_shapes = _spec(profile, critic_layers)
    if set(actor) != set(a_shapes):
        raise ValueError(f"expected the exact {len(a_shapes)}-tensor training actor")
    if set(critic) != set(c_shapes):
        raise ValueError(f"expected the exact {len(c_shapes)}-tensor critic for critic_layers={critic_layers}")
    a = {k: _f32("actor/" + k, actor[k], s) for k, s in a_shapes.items()}
    c = {k: _f32("critic/" + k, critic[k], s) for k, s in c_shapes.items()}
    from .export import _engine
    tab, engine = _engine(tables)
    pure = {k: v for k, v in a.items() if k not in AUX_KEYS}
    aux = {k: v for k, v in a.items() if k in AUX_KEYS}
    sch = training_schedule(int(update), int(frames), 6_000_000_000)
    doc = dict(
        format=BUNDLE_FORMAT, schema_major=SCHEMA_MAJOR, schema_minor=SCHEMA_MINOR, observer_abi_version=3,
        profile=profile, critic_mode=cfg.crit_mode, critic_layers=int(critic_layers),
        cap_tile=float(cfg.cap_tile), ghost_horizon=60, ghost_idle_mode=1, default_eval_temps=[1.0, 0.5, 0.5],
        update=int(update), frames=int(frames),
        beta_prior=sch["beta_prior"], beta_tile=sch["beta_tile"], stage=sch["stage"],
        actor_param_count=int(sum(x.size for x in pure.values())),
        aux_param_count=int(sum(x.size for x in aux.values())),
        critic_param_count=int(sum(x.size for x in c.values())),
        actor_tensors=len(a), critic_tensors=len(c),
        actor_layout_sha256=_layout_sha(a_shapes), critic_layout_sha256=_layout_sha(c_shapes),
        actor_sha256=group_digest(pure), aux_sha256=group_digest(aux), critic_sha256=group_digest(c),
        value_bins=VALUE_BINS, value_centers=list(VALUE_CENTERS),
        schedule_note="beta_prior, beta_tile and stage are training_schedule(update, frames, 6e9)",
        **engine,
    )
    if learner_scalars:
        doc["learner"] = {k: (int(v) if isinstance(v, (int, np.integer)) else v)
                          for k, v in learner_scalars.items()}
    if extra:
        doc.update(extra)
    arrays = {"actor/" + k: v for k, v in a.items()}
    arrays.update({"critic/" + k: v for k, v in c.items()})
    arrays[TAB] = tab
    return _write(Path(path), arrays, doc)


def load_train_bundle(path: Path | str, tables=None, *, expected_sha256: str | None = None,
                      profile: str | None = None, critic_layers: int | None = None):
    """Return ``(actor, critic, static_tab, doc)`` after full verification.

    ``tables`` (a CrSimV2TablesHandle) additionally checks the four engine fingerprints and that
    the embedded STATIC_TAB equals the engine's own table.
    """
    npz, doc = _read(path, BUNDLE_FORMAT, expected_sha256)
    if profile is not None and doc.get("profile") != profile:
        raise ValueError(f"bundle profile {doc.get('profile')!r} differs from --profile {profile!r}")
    if critic_layers is not None and doc.get("critic_layers") != critic_layers:
        raise ValueError(f"bundle critic_layers={doc.get('critic_layers')} differs from {critic_layers}")
    cfg, a_shapes, c_shapes = _spec(doc["profile"], doc["critic_layers"])
    if (doc.get("schema_major"), doc.get("schema_minor")) != (SCHEMA_MAJOR, SCHEMA_MINOR):
        raise ValueError("unsupported observation schema")
    if doc.get("critic_mode") != cfg.crit_mode:
        raise ValueError("unsupported critic mode")
    if (doc.get("actor_layout_sha256") != _layout_sha(a_shapes)
            or doc.get("critic_layout_sha256") != _layout_sha(c_shapes)):
        raise ValueError("bundle layout differs from this code's model definition")
    with zipfile.ZipFile(npz) as zf:
        _check_members(zf, {"actor/" + k for k in a_shapes} | {"critic/" + k for k in c_shapes} | {TAB})
        actor = {k: _member(zf, "actor/" + k, s, "<f4") for k, s in a_shapes.items()}
        critic = {k: _member(zf, "critic/" + k, s, "<f4") for k, s in c_shapes.items()}
        tab = _member(zf, TAB, TAB_SHAPE, "<f4")
    pure = {k: v for k, v in actor.items() if k not in AUX_KEYS}
    aux = {k: v for k, v in actor.items() if k in AUX_KEYS}
    for name, got in (("actor_sha256", group_digest(pure)), ("aux_sha256", group_digest(aux)),
                      ("critic_sha256", group_digest(critic)), ("static_tab_sha256", group_digest({TAB: tab}))):
        if got != doc.get(name):
            raise ValueError(f"bundle {name} mismatch")
    if tables is not None:
        _check_engine(doc, tables)
        if not np.array_equal(tab, np.asarray(tables.static_tables_v4()[0], np.float32)):
            raise ValueError("embedded STATIC_TAB differs from the engine table")
    return actor, critic, tab, doc


# --------------------------------------------------------------------------- optimizer state

def save_opt_bundle(path: Path | str, learner_host: Mapping[str, Any], *, bundle_doc: Mapping[str, Any],
                    update: int) -> dict:
    """Write the actor/PPG/critic AdamW moments and step counters, bound to a train bundle."""
    _, a_shapes, c_shapes = _spec(bundle_doc["profile"], bundle_doc["critic_layers"])
    if int(update) != int(bundle_doc["update"]):
        raise ValueError("optimizer update differs from the train bundle update")
    families = dict(actor=(learner_host["actor"], a_shapes), ppg=(learner_host["ppg_opt"], a_shapes),
                    critic=(learner_host["critic"], c_shapes))
    arrays, steps, digests = {}, {}, {}
    for name, (opt, shapes) in families.items():
        for moment in ("m", "v"):
            group = opt[moment]
            if set(group) != set(shapes):
                raise ValueError(f"{name}_{moment} keys differ from the model layout")
            part = {k: _f32(f"{name}_{moment}/{k}", group[k], s) for k, s in shapes.items()}
            digests[f"{name}_{moment}_sha256"] = group_digest(part)
            arrays.update({f"{name}_{moment}/{k}": v for k, v in part.items()})
        arrays[f"{name}_t"] = _i32(f"{name}_t", opt["t"])
        steps[name] = int(arrays[f"{name}_t"])
    doc = dict(
        format=OPT_FORMAT, profile=bundle_doc["profile"], critic_layers=int(bundle_doc["critic_layers"]),
        update=int(update), bundle_sha256=bundle_doc["npz_sha256"],
        optimizer_steps=[steps["actor"], steps["critic"], steps["ppg"]],
        optimizer_steps_order=["actor", "critic", "ppg"],
        adamw=dict(b1=0.9, b2=0.99, eps=1e-7, weight_decay=1e-4, clip_global_norm=2.0),
        **digests,
    )
    return _write(Path(path), arrays, doc)


def load_opt_bundle(path: Path | str, bundle_doc: Mapping[str, Any], *, expected_sha256: str | None = None):
    """Return ``(opt, doc)`` with ``opt = {actor|ppg|critic: {m, v, t}}`` after full verification."""
    npz, doc = _read(path, OPT_FORMAT, expected_sha256)
    if doc.get("bundle_sha256") != bundle_doc.get("npz_sha256"):
        raise ValueError("optimizer state belongs to a different train bundle")
    if (doc.get("update"), doc.get("profile"), doc.get("critic_layers")) != (
            bundle_doc.get("update"), bundle_doc.get("profile"), bundle_doc.get("critic_layers")):
        raise ValueError("optimizer state and train bundle disagree on update/profile/critic_layers")
    _, a_shapes, c_shapes = _spec(doc["profile"], doc["critic_layers"])
    shapes = dict(actor=a_shapes, ppg=a_shapes, critic=c_shapes)
    expected = {f"{n}_t" for n in OPT_GROUPS}
    for n in OPT_GROUPS:
        expected |= {f"{n}_{m}/{k}" for m in ("m", "v") for k in shapes[n]}
    out = {}
    with zipfile.ZipFile(npz) as zf:
        _check_members(zf, expected)
        for n in OPT_GROUPS:
            fam = {}
            for m in ("m", "v"):
                fam[m] = {k: _member(zf, f"{n}_{m}/{k}", s, "<f4") for k, s in shapes[n].items()}
                if group_digest(fam[m]) != doc.get(f"{n}_{m}_sha256"):
                    raise ValueError(f"{n}_{m} SHA-256 mismatch")
                if m == "v" and any((x < 0).any() for x in fam[m].values()):
                    raise ValueError(f"negative second moment in {n}_v")
            fam["t"] = np.int32(_member(zf, f"{n}_t", (), "<i4"))
            out[n] = fam
    steps = [int(out["actor"]["t"]), int(out["critic"]["t"]), int(out["ppg"]["t"])]
    if steps != doc.get("optimizer_steps"):
        raise ValueError("optimizer step counters differ from the manifest")
    return out, doc
