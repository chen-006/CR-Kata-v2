"""Training-only deck inventory, immutable reset specs and role-preserving proposals.

The signed input projects the 900 original training rows onto the six listed
fields, in split order. Only sorted SHA-256 digests are retained for exclusions:
all held-out 8-byte keys and the existing disallowed 7-card subsets. No outcomes,
source URLs, player identifiers or model weights enter the inventory.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from train_v2.contracts import DeckSpecV2
from train_v2.schema_v2 import CHAMPION_V2_IDS, load_schema_v2

ASSET = Path(__file__).with_name("assets") / "decks_42.json"
ASSET_SHA256 = "26597ebee299966aef63ad2bd81cdc5465ebe8b0a3f2bf9b2ad9f4af07d7e388"
STANDARD, MODERN = 0, 1
EMPTY = (0,) * 8


def project_inventory(corpus: bytes, split: bytes, exclusions: bytes) -> bytes:
    """Reproduce the signed inventory from the three pinned training inputs.

    An offline audit helper. Runtime training only reads ASSET.
    """
    pins = dict(source="0af1717f54af12c38a919b1ebdbbc63b8153f1f694861520c78e7f98ea846f12",
                split="f144d8e6f3adac6a3991afd21b6167aba7359555b671865b1acbbe24d283b3a5",
                exclusions="7a488dca86f168bbde05e9d830d16f2c0840b7d1380e26258a17428910626262")
    for raw, digest in zip((corpus, split, exclusions), pins.values()):
        if sha256(raw).hexdigest() != digest:
            raise ValueError("unsigned deck source")
    rows, partition = json.loads(corpus)["decks"], json.loads(split)
    if (partition["corpus_sha256"] != pins["source"] or len(rows) != 1000 or
            sorted(partition["train_indices"] + partition["val_indices"]) != list(range(1000))):
        raise ValueError("invalid deck split")
    cols = ["deck_id", "archetype_id", "card_ids", "slot_flags", "tower_troop_idx"]
    selected = [[*(rows[i][c] for c in cols), bool(rows[i]["evidence"]["slots_observed"])]
                for i in partition["train_indices"]]
    data = dict(**pins, crtb=load_schema_v2().bin_sha256, cols=cols + ["modern_eligible"],
                train=selected, exclude7=json.loads(exclusions),
                exclude8=sorted(_digest(rows[i]["card_ids"]).hex() for i in partition["val_indices"]))
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    raw = text.replace('],["crv3_', '],\n["crv3_').encode("ascii") + b"\n"
    if sha256(raw).hexdigest() != ASSET_SHA256:
        raise ValueError("training inventory drift")
    return raw


@lru_cache(maxsize=1)
def _inventory():
    raw = ASSET.read_bytes()
    if sha256(raw).hexdigest() != ASSET_SHA256:
        raise ValueError("training inventory SHA-256 mismatch")
    data = json.loads(raw)
    for k, n in (("exclude7", 136), ("exclude8", 100)):
        data[k] = frozenset(bytes.fromhex(x) for x in data[k])
        if len(data[k]) != n:
            raise ValueError(f"wrong size for {k}")
    return data


@lru_cache(maxsize=1)
def _schema():
    s = load_schema_v2()
    if s.bin_sha256 != _inventory()["crtb"] or s.v2_base_to_evo[114] != 126:
        raise ValueError("unrecognized card table")
    return s


def _digest(ids):
    return sha256(bytes(sorted(int(i) for i in ids))).digest()


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


def assert_generated_deck(card_ids):
    """Run both disjointness checks for every sampled or generated deck."""
    ids = tuple(card_ids)
    if (len(ids) != 8 or not all(_integer(i) and 1 <= i <= 124 for i in ids)
            or len(set(ids)) != 8):
        raise ValueError("expected eight distinct 1-based card IDs")
    inv = _inventory()
    canonical = bytes(sorted(int(x) for x in ids))
    if sha256(canonical).digest() in inv["exclude8"]:
        raise ValueError("reserved validation deck")
    if any(sha256(bytes(x)).digest() in inv["exclude7"] for x in combinations(canonical, 7)):
        raise ValueError("excluded seven-card subset")
    return True


@dataclass(frozen=True, slots=True)
class Deck:
    deck_id: str
    archetype_id: int
    card_ids: tuple[int, ...]
    slot_flags: tuple[int, ...]
    tower_troop_idx: int
    modern_eligible: bool
    mutated: bool = False
    evo114_added: bool = False

    def spec(self, mode: int) -> DeckSpecV2:
        return _to_spec(self, mode)


def _form_ok(card, flag):
    s = _schema()
    return ((flag == 0) or (flag == 1 and s.v2_base_to_evo[card] > 0)
            or (flag == 2 and 171 <= s.v2_base_to_hero[card] <= 188))


def validate(deck: Deck) -> Deck:
    ids, flags = deck.card_ids, deck.slot_flags
    assert_generated_deck(ids)
    champions = len(CHAMPION_V2_IDS.intersection(ids))
    total = sum(int(_schema().v2_card_cost[c]) for c in ids)
    if (tuple(sorted(ids)) != ids or not 19 <= total <= 41 or champions > 1
            or len(flags) != 8 or flags.count(1) > 2 or flags.count(2) + champions > 2
            or any(not _integer(f) or not _form_ok(c, f) for c, f in zip(ids, flags))
            or not _integer(deck.tower_troop_idx) or deck.tower_troop_idx not in range(4)
            or not _integer(deck.archetype_id) or deck.archetype_id not in range(8)
            or (not deck.modern_eligible and (any(flags) or deck.tower_troop_idx))
            or (deck.evo114_added and (114, 1) not in zip(ids, flags))):
        raise ValueError(f"illegal training deck {deck.deck_id}")
    return deck


@lru_cache(maxsize=4096)
def _to_spec(deck, mode):
    validate(deck)
    if mode not in (STANDARD, MODERN) or (mode and not deck.modern_eligible):
        raise ValueError("mode not supported by this deck")
    return DeckSpecV2(card_ids=deck.card_ids, is_modern=bool(mode),
                      slot_flags=deck.slot_flags if mode else EMPTY,
                      tower_troop_idx=deck.tower_troop_idx if mode else 0,
                      deck_id=deck.deck_id, archetype_id=deck.archetype_id,
                      avg_elixir=sum(int(_schema().v2_card_cost[c]) for c in deck.card_ids) / 8)


@lru_cache(maxsize=1)
def load_decks() -> tuple[Deck, ...]:
    rows = []
    for key, arch, ids, flags, tower, modern in _inventory()["train"]:
        d = validate(Deck(key, arch, tuple(ids), tuple(flags), tower, modern))
        # Explicitly mark the generated extension. Preserve every observed
        # assignment and use only a vacant evolution slot.
        if modern and 114 in ids and flags[ids.index(114)] == 0 and flags.count(1) < 2:
            fixed = tuple(1 if c == 114 else f for c, f in zip(ids, flags))
            d = validate(replace(d, slot_flags=fixed, evo114_added=True))
        rows.append(d)
    forms = [{c for d in rows for c, f in zip(d.card_ids, d.slot_flags) if f == k}
             for k in (1, 2)]
    if (len(rows) != 900 or len({d.card_ids for d in rows}) != 900
            or len({d.deck_id for d in rows}) != 900
            or {c for d in rows for c in d.card_ids} != set(range(1, 125))
            or len(forms[0]) != 46 or 114 not in forms[0] or len(forms[1]) != 18
            or {d.tower_troop_idx for d in rows} != set(range(4))):
        raise ValueError("training coverage mismatch")
    return tuple(rows)


@lru_cache(maxsize=1)
def classic_core_80() -> tuple[Deck, ...]:
    """Canonical 10 per archetype, filling any shortfall in global hash order."""
    pool = sorted((d for d in load_decks() if not CHAMPION_V2_IDS.intersection(d.card_ids)),
                  key=lambda d: _digest(d.card_ids))
    chosen = [d for arch in range(8) for d in [x for x in pool if x.archetype_id == arch][:10]]
    if len(chosen) < 80:
        chosen.extend([d for d in pool if d not in chosen][:80 - len(chosen)])
    if len(set(chosen)) != 80:
        raise ValueError("insufficient distinct Standard openings")
    for d in chosen:
        d.spec(STANDARD)
    return tuple(chosen)


def deck_manifest():
    inv, core, rows = _inventory(), classic_core_80(), load_decks()
    return dict(inventory_sha256=ASSET_SHA256, source_sha256=inv["source"],
                split_sha256=inv["split"], exclusion_sha256=inv["exclusions"],
                train_sha256=sha256(b"".join(bytes(d.card_ids + d.slot_flags +
                    (d.archetype_id, d.tower_troop_idx, d.modern_eligible)) for d in rows)).hexdigest(),
                train_count=len(rows), modern_count=sum(d.modern_eligible for d in rows),
                evo114_generated=[d.deck_id for d in rows if d.evo114_added],
                classic_core_80=[dict(id=d.deck_id, arch=d.archetype_id, cards=list(d.card_ids))
                                 for d in core],
                core_sha256=sha256(b"".join(bytes(d.card_ids) for d in core)).hexdigest())


# Main attackers by archetype. Protect all present primary win conditions
# (including split-lane and dual-condition decks), not just the costliest troop.
_ARCH_KEYS = ((37, 64, 63), (89, 92), (19, 23, 28, 29, 33, 36, 44),
              (10, 60, 55, 45, 115, 116), (100, 67, 75, 72, 58),
              (47, 86, 102), (6, 44), (63, 65, 73, 79))
_WIN_CARDS = frozenset(c for keys in _ARCH_KEYS for c in keys)


def win_conditions(deck: Deck) -> frozenset[int]:
    locked = _WIN_CARDS.intersection(deck.card_ids)
    if not locked:
        # Hybrid counterpush without a canonical tower threat.
        costs = _schema().v2_card_cost
        locked = frozenset((max(deck.card_ids, key=lambda c: (int(costs[c]), c)),))
    return locked


@lru_cache(maxsize=1)
def _replacements():
    """Group by spell / building / troop, target layer, air and Champion role."""
    s = _schema()
    def role(c):
        spell, building = bool(s.v2_card_is_spell[c]), bool(s.v2_card_is_building[c])
        return (spell, building, c in CHAMPION_V2_IDS, bool(s.card_field_props["is_air"][c]),
                bool(s.card_field_props["attacks_air"][c]) and not spell)
    table = {}
    for old in range(1, 125):
        for flag in range(3):
            table[old, flag] = tuple(
                c for c in range(1, 125) if c != old and c not in _WIN_CARDS
                and role(c) == role(old) and _form_ok(c, flag)
                and abs(int(s.v2_card_cost[c]) - int(s.v2_card_cost[old])) <= 1)
    return table


@lru_cache(maxsize=1)
def _registered():
    return frozenset(d.card_ids for d in load_decks())


def mutate_one(deck: Deck, rng: np.random.Generator) -> Deck:
    """Choose a valid replacement uniformly from the role-compatible options."""
    validate(deck)
    locked = win_conditions(deck)
    choices = [(pos, c) for pos, (old, f) in enumerate(zip(deck.card_ids, deck.slot_flags))
               if old not in locked and not (old == 114 and deck.evo114_added)
               for c in _replacements()[old, f] if c not in deck.card_ids]
    for k in rng.permutation(len(choices)):
        pos, card = choices[k]
        pairs = list(zip(deck.card_ids, deck.slot_flags))
        pairs[pos] = card, pairs[pos][1]
        ids, flags = map(tuple, zip(*sorted(pairs)))
        if ids in _registered():
            continue
        child = replace(deck, card_ids=ids, slot_flags=flags, mutated=True,
                        deck_id="m_" + _digest(ids).hex())
        if win_conditions(child) != locked:
            continue
        try:
            return validate(child)
        except ValueError:
            continue
    raise ValueError(f"no legal role-preserving proposal for {deck.deck_id}")

