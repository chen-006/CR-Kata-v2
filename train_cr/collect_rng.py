"""Versioned, stateless counter streams in physical-seat coordinates."""
from __future__ import annotations

import numpy as np

RNG_VERSION = "splitmix64-physical-seat-v1"
_ACTION = 0x414354
_DROP = 0x44524F50
_PROBE = 0x50524F4245
_U = np.uint64


def _mix(x):
    # All arithmetic is explicitly modulo 2**64, including scalar keys.
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=_U) + _U(0x9E3779B97F4A7C15)
        z = (z ^ (z >> _U(30))) * _U(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> _U(27))) * _U(0x94D049BB133111EB)
        return z ^ (z >> _U(31))


def _derive(seed, *fields):
    x = _mix(_U(int(seed) & ((1 << 64) - 1)))
    for field in fields:
        x = _mix(x ^ np.asarray(field, dtype=_U))
    return x


def first_sides(e):
    """Physical player occupying the logical first seat, chip-major."""
    if e <= 0 or e % 2:
        raise ValueError("E must be positive and even")
    j = np.arange(e)
    return np.tile(np.where(j < e // 2, 0, (j - e // 2) & 1).astype(np.uint8), 4)


def card_caps(e):
    if e <= 0 or e % 2:
        raise ValueError("E must be positive and even")
    return tuple(sorted({max(1, 8 * e // d) for d in (16, 8, 4, 2, 1)}))


def _base(seed, bank, e, purpose):
    # [chip, logical side, row]. The random field itself uses physical side.
    side = first_sides(e).reshape(4, 1, e) ^ np.arange(2, dtype=_U)[None, :, None]
    return _derive(seed, purpose, bank, np.arange(4)[:, None, None],
                   np.arange(e)[None, None, :], side)


def action_keys(seed, bank, episode, decision):
    """[C,2E,3,2] uint32. Each head consumes a distinct Threefry key."""
    e = episode.shape[-1]
    x = _mix(_base(seed, bank, e, _ACTION) ^ np.asarray(episode[:, None], _U))
    x = _mix(x ^ np.asarray(decision[:, None], _U))
    x = _mix(x[..., None] ^ np.arange(3, dtype=_U)).reshape(4, 2 * e, 3)
    return np.stack((x >> _U(32), x), axis=-1).astype(np.uint32)


def _unit(words):
    return (words >> _U(11)).astype(np.float64) * (2.0 ** -53)


def drop_bits(seed, bank, e, clock, rate):
    """The next observation's episode is unknown until step returns.

    Its persisted monotone clock is known in advance, even for auto-resets.
    """
    if clock < 0 or not 0 <= rate <= 1:
        raise ValueError("invalid clock or drop rate")
    logical = _unit(_mix(_base(seed, bank, e, _DROP) ^ _U(clock))) < rate
    logical[:, 1, e // 2:] = False
    p = first_sides(e)
    mask = logical.swapaxes(1, 2).reshape(-1, 2)
    return np.where(p[:, None], mask[:, ::-1], mask).astype(np.uint8)


def probe_keys(seed, bank, episode, decision):
    e = episode.shape[-1]
    x = _mix(_base(seed, bank, e, _PROBE) ^ np.asarray(episode[:, None], _U))
    x = _mix(x ^ np.asarray(decision[:, None], _U))
    return _unit(_mix(x[..., None] ^ np.arange(3, dtype=_U))).reshape(4, 2 * e, 3)
