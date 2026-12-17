"""Single-battle Schema 4.2 interface. Only --verify imports PyTorch.

--verify plays a 600-tick battle with the pure actor and the release sampler. With
--decision weights/decision.json it plays the same battle with the gate_sharp public
sampler (runtime/apex18m_decision.py) and also checks that its actions are unchanged
under the private-state perturbation.
"""
import argparse
import ctypes as C
import hashlib
import json
from operator import index
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Repository layout uses sim/build; the standalone EvalKit zip uses engine/build.
BUILD = next((d for d in (ROOT / "sim" / "build", ROOT / "engine" / "build")
              if any((d / n).is_file() for n in ("libcrsim_v2.dll", "libcrsim_v2.so"))),
             ROOT / "sim" / "build")
WEIGHTS = HERE.parent / "weights"
ACTOR = WEIGHTS / "actor_u008100.npz"
AUX_HEADS = WEIGHTS / "aux_heads_u008100.npz"
I, P, U, S = C.c_int32, C.c_void_p, C.c_uint64, C.c_char_p


class Deck(C.Structure):
    _fields_ = [("card_ids", I * 8), ("slot_flags", I * 8), ("tower_troop_idx", I),
                ("card_level", I), ("king_level", I), ("is_modern", I)]


def _library():
    lib = C.CDLL(str(BUILD / ("libcrsim_v2.dll" if sys.platform == "win32" else "libcrsim_v2.so")))
    def bind(name, result, *args):
        fn = getattr(lib, "crsim_v2_" + name)
        fn.restype, fn.argtypes = result, args
        setattr(lib, name, fn)
    bind("last_error", S)
    bind("abi_version", I)
    bind("observer_abi_version", I)
    bind("tables_load", P, S, P, P, P)
    bind("tables_free", None, P)
    bind("query_obs_v4", I, P, P, P, P)
    bind("static_tables_v4", I, P, P, U, P)
    bind("card_desc_v4", I, P, P, U, P)
    bind("battle_create", P, P)
    bind("battle_free", None, P)
    bind("battle_init_deck", I, P, I, I, I, C.POINTER(Deck), C.POINTER(Deck))
    bind("battle_extract_obs_v4_public", I, P, I, I, I, P, P, P)
    bind("battle_submit_action", I, P, I, I, I, P)
    bind("battle_step", I, P, I)
    bind("battle_state_hash", U, P)
    bind("battle_is_over", I, P)
    bind("battle_clone_active", I, P, P)
    bind("battle_debug_perturb_private_state", I, P, I, I, I, I, I)
    return lib


def _aligned(shape, dtype=np.uint32):
    raw = np.empty(int(np.prod(shape)) * 4 + 63, np.uint8)
    start = -raw.ctypes.data % 64
    return raw[start:start + raw.size - 63].view(dtype).reshape(shape)


def paired_seed_words(pair_seed: int, swap: bool = False) -> tuple[int, int, int]:
    """Mirror VecEnv's staged seed path, including BattleRandom shuffle compensation."""
    mask = (1 << 64) - 1
    sr = index(pair_seed) ^ 0xD1B54A32D192ED03
    words = []
    for _ in range(3):
        sr = (sr + 0x9E3779B97F4A7C15) & mask
        z = ((sr ^ (sr >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        words.append((z ^ (z >> 31)) & 0x7FFF_FFFF)
    seed, blue, red = words
    if swap:
        state = seed
        draws = []
        for _ in range(2):
            state = state or -1
            state = I(state ^ (state << 13)).value
            state ^= state >> 17
            state = I(state ^ (state << 5)).value
            draws.append(abs(state) % 0x0FFF_FFFF)
        dx = draws[1] - draws[0]
        blue, red = I(red + dx).value, I(blue - dx).value
    return seed, blue, red


class _Handle:
    ptr = None
    _battles = 0

    def _check(self, rc):
        if rc:
            raise RuntimeError(f"CRSim rc={rc}, {self.lib.last_error()!r}")

    def close(self):
        if self._battles:
            raise RuntimeError("Close battles before the engine")
        if self.ptr:
            if hasattr(self, "engine"):
                self.engine._battles -= 1
            self._free(self.ptr)
            self.ptr = None

    def __enter__(self): return self

    def __exit__(self, *exc): self.close()

    __del__ = close


class CrSimV4Engine(_Handle):
    paired_seed_words = staticmethod(paired_seed_words)

    def __init__(self, actor=ACTOR):
        lib = self.lib = _library()
        m = json.loads(Path(actor).with_suffix(".json").read_bytes())
        vocab = (HERE / "card_vocab_v4.json").read_bytes()
        if hashlib.sha256(vocab).hexdigest() != "c30956819a223ae441b1675872e3e7b0587479f8d957962fb37b90e9ee583ce0":
            raise ValueError("Unexpected vocabulary")
        v = self.vocab = json.loads(vocab)
        table = BUILD / "tables_17.456.261210.bin"
        version, digest = (C.c_uint32 * 3)(), (C.c_ubyte * 32)()
        self._check(lib.query_obs_v4(*(C.byref(version, i) for i in (0, 4, 8)), digest))
        if (tuple(version) != (4, 2, 3712) or lib.abi_version() != v["abi_version"]
                or lib.observer_abi_version() != m["observer_abi_version"]):
            raise ValueError("Schema or ABI mismatch")
        h = self.hashes = dict(schema=bytes(digest).hex(), crtb=hashlib.sha256(table.read_bytes()).hexdigest())
        if h["crtb"] != v["bin_sha256"]:
            raise ValueError("CRTB mismatch")
        self._free = lib.tables_free
        self.ptr = lib.tables_load(str(table).encode(), (I * 256)(*v["v2_card_to_table_card"]),
                                   (I * 35)(*v["v2_ability_to_table"]), (I * 4)(*v["v2_tower_to_support"]))
        self._check(not self.ptr)
        for key, fn, shape in [("static_tab", lib.static_tables_v4, (2048, 64)),
                               ("card_desc", lib.card_desc_v4, (516, 24))]:
            a = _aligned(shape, np.float32)
            self._check(fn(self.ptr, a.ctypes.data, a.size, digest))
            b = np.load(WEIGHTS / (key + "_v4.npy"), allow_pickle=False)
            h[key] = hashlib.sha256(a).hexdigest()
            if (b.shape != shape or b.dtype != a.dtype or a.tobytes() != b.tobytes()
                    or h[key] != bytes(digest).hex()):
                raise ValueError(f"Invalid table {key}")
        for key, value in h.items():
            if value != m[key + "_sha256"]:
                raise ValueError(f"Actor mismatch for {key}")

    def deck_from_names(self, cards, evo_slots=(), hero_slots=(), tower_troop=0, card_level=11, king_level=11):
        ids = [self.vocab["name_to_v2_card"][c] for c in cards]
        if len(ids) != 8 or len(set(ids)) != 8 or not all(1 <= x <= 124 for x in ids):
            raise ValueError("Expected 8 distinct base cards")
        flags = [0] * 8
        for flag, slots, key in [(1, evo_slots, "base_to_evo"), (2, hero_slots, "base_to_hero")]:
            for i in slots:
                if i not in range(8) or flags[i] or not self.vocab[key][ids[i]]:
                    raise ValueError(f"Invalid {key} slot {i}")
                flags[i] = flag
        return Deck((I * 8)(*ids), (I * 8)(*flags), tower_troop, card_level, king_level,
                    int(any(flags) or tower_troop != 0))


class CrSimV4Battle(_Handle):
    def __init__(self, engine):
        self.engine, self.lib = engine, engine.lib
        self._free, self.ptr = self.lib.battle_free, self.lib.battle_create(engine.ptr)
        self._check(not self.ptr)
        engine._battles += 1

    def init_deck(self, seed, blue_deck, red_deck, blue_player_word=101, red_player_word=202):
        self._check(self.lib.battle_init_deck(self.ptr, seed, blue_player_word, red_player_word,
                                               blue_deck, red_deck))

    def init_paired_deck(self, pair_seed, blue_deck, red_deck, swap_player_words=False):
        seed, blue, red = paired_seed_words(pair_seed, swap_player_words)
        self.init_deck(seed, blue_deck, red_deck, blue, red)

    def extract_obs_v4_public(self, side, ghost_horizon=60, ghost_idle_mode=1):
        if side not in (0, 1):
            raise ValueError("Expected side 0 or 1")
        w, o, fault = _aligned((3712,)), _aligned((4, 576, 4)), C.c_ubyte()
        self._check(self.lib.battle_extract_obs_v4_public(self.ptr, side, ghost_horizon, ghost_idle_mode,
                                                          w.ctypes.data, o.ctypes.data, C.byref(fault)))
        if w[88:104].any() or not (w[368:384] == 0xffffffff).all() or w[3200:].any():
            raise RuntimeError("Private fields populated")
        return w, o, fault.value

    def submit_action(self, side, slot, tile=0):
        if side not in (0, 1) or slot not in range(7) or tile not in range(576):
            raise ValueError("Invalid seat, slot or tile")
        reason = I()
        rc = self.lib.battle_submit_action(self.ptr, side, slot, tile, C.byref(reason))
        if rc < 0:
            self._check(rc)
        return rc == 0, reason.value

    def step(self, ticks=1):
        self._check(self.lib.battle_step(self.ptr, ticks))

    def state_hash(self): return self.lib.battle_state_hash(self.ptr)

    def is_over(self): return bool(self.lib.battle_is_over(self.ptr))

    def clone_active_to(self, dst):
        if dst is self or dst.engine is not self.engine:
            raise ValueError("Clone into a different battle on the same engine")
        self._check(self.lib.battle_clone_active(self.ptr, dst.ptr))

    def debug_perturb_private_state(self, target_side, new_elixir_units, new_rng_state,
                                    inject_hidden_play_slot=-1, inject_hidden_tile_self=0):
        self._check(self.lib.battle_debug_perturb_private_state(
            self.ptr, target_side, new_elixir_units, new_rng_state, inject_hidden_play_slot, inject_hidden_tile_self))


HOG = "HogRider Musketeer IceGolemite IceSpirits Skeletons Cannon Fireball Log".split()
BAIT = "GoblinBarrel Knight Princess GoblinGang InfernoTower IceSpirits Rocket Log".split()


def load_decision(path):
    """Read a decision.json, return (actor path, Settings, sample_action). Refuses edited settings."""
    sys.path.insert(0, str(HERE))  # Also works under python -I.
    from apex18m_decision import Settings, sample_action
    path = Path(path)
    meta = json.loads(path.read_bytes())
    policy = Settings(**meta["settings"])
    if policy.encode() != meta["mode"]:
        raise ValueError("decision.json settings do not match its mode code")
    return path.parent / meta["actor"], meta, policy, sample_action


def verify(actor, device, aux_heads=None, decision=None):
    sys.path.insert(0, str(HERE))  # Also works under python -I.
    from apex18m_torch import BUNDLE_FORMAT, Apex18MActor, init_seat_rng, sha256_file, torch
    torch.set_num_threads(1)
    policy = None
    if decision is not None:
        paired, meta, policy, decide = load_decision(decision)
        actor = Path(actor or paired)
        if sha256_file(actor) != meta["npz_sha256"]:
            raise ValueError(f"{Path(decision).name} is bound to {meta['actor']} "
                             f"(npz_sha256 {meta['npz_sha256'][:12]}...), not {actor.name}")
        print(f"Decision policy {meta['mode']} on {actor.name}")
    actor = Path(actor or ACTOR)
    bundle = json.loads(Path(actor).with_suffix(".json").read_bytes()).get("format") == BUNDLE_FORMAT
    bot = Apex18MActor(actor, aux_heads=None if bundle else aux_heads, device=device)
    if bot.has_value_head:
        print("Public value head loaded:", "train bundle" if bundle else Path(aux_heads).name)
    seed = 8100
    rng = [init_seat_rng(seed, s) for s in (0, 1)]
    checked = set()
    counts, plays = np.zeros(16, np.int64), 0
    with CrSimV4Engine(actor) as e, CrSimV4Battle(e) as b, CrSimV4Battle(e) as clone:
        print("SHA256 OK", e.hashes)
        b.init_paired_deck(seed, e.deck_from_names(HOG), e.deck_from_names(BAIT))
        for tick in range(0, 600, 5):
            obs = [b.extract_obs_v4_public(s) for s in (0, 1)]
            for s, (w, o, fault) in enumerate(obs):
                if fault:
                    raise RuntimeError(f"tick={tick} side={s} fault={fault}")
                counts += np.count_nonzero(o.view(np.int8).reshape(-1, 16), axis=0)
                if tick >= 300 and s not in checked and o.view(np.int8).reshape(-1, 16)[:, :15].any():
                    b.clone_active_to(clone)
                    if clone.state_hash() != b.state_hash():
                        raise RuntimeError("Clone mismatch")
                    clone.debug_perturb_private_state(1-s, 100000, 1234567, 0, 135)
                    x, y, err = clone.extract_obs_v4_public(s)
                    if err or clone.state_hash() == b.state_hash() or not np.array_equal(w, x) or not np.array_equal(o, y):
                        raise RuntimeError(f"Privacy check failed for seat {s}")
                    real, pert = bot.forward_batch(w, o), bot.forward_batch(x, y)
                    if any(a.tobytes() != b_.tobytes() for a, b_ in zip(real, pert)):
                        raise RuntimeError(f"Policy logits privacy check failed for seat {s}")
                    if policy is not None:
                        if decide(bot, w, o, rng[s], policy) != decide(bot, x, y, rng[s], policy):
                            raise RuntimeError(f"Decision privacy check failed for seat {s}")
                    checked.add(s)
                    print(f"tick={tick} side={s} packed, EffectOracle and policy logits 0-bit diff"
                          + ("; decision action identical" if policy is not None else ""))
                    if bot.has_value_head:
                        v_real = bot.forward_batch(w, o, return_value=True)[2]
                        v_pert = bot.forward_batch(x, y, return_value=True)[2]
                        if v_real.tobytes() != v_pert.tobytes():
                            raise RuntimeError(f"Value head privacy check failed for seat {s}")
                        print(f"tick={tick} side={s} value_logits 0-bit diff under private perturbation")
                if bot.has_value_head and tick in (150, 300, 450):
                    value, win_prob, _ = bot.predict_value(w, o)
                    print(f"tick={tick} side={s} public value={value[0]:+.4f} win_prob={win_prob[0]:.4f}")
            for s, (w, o, _) in enumerate(obs):
                if policy is None:
                    slot, tile, rng[s] = bot.sample_action(w, o, rng_state=rng[s])
                else:
                    slot, tile, rng[s] = decide(bot, w, o, rng[s], policy)
                ok, reason = b.submit_action(s, slot, tile)
                if not ok:
                    raise RuntimeError(f"Rejected action at tick {tick}, reason={reason}")
                if slot:
                    plays += 1
                    print(f"tick={tick} side={s} slot={slot} tile={tile}")
            b.step(5)
        if not plays or len(checked) != 2:
            raise RuntimeError("Expected plays and non-mask effects for both privacy checks")
        print("EffectOracle ch0..15 nonzero:", counts.tolist())
        mode = "pure STANDARD" if policy is None else "decision " + meta["mode"]
        print(f"VERIFY PASS actor={actor.name} sampler={mode} device={device} "
              f"ticks=600 plays={plays} faults=0 refusals=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--actor", type=Path, default=None,
                        help=f"pure actor .npz, or a train bundle .npz (carries its own value head); "
                             f"default {ACTOR.name}, or the actor named in --decision")
    parser.add_argument("--aux-heads", type=Path, default=None,
                        help=f"aux heads archive for the value head (default with {ACTOR.name}: "
                             f"{AUX_HEADS.name} if present)")
    parser.add_argument("--decision", type=Path, default=None,
                        help="decision.json of the gate_sharp public sampler (binds its own actor)")
    args = parser.parse_args()
    aux = args.aux_heads
    if aux is None and args.decision is None and args.actor in (None, ACTOR) and AUX_HEADS.exists():
        aux = AUX_HEADS  # the aux heads are bound to actor_u008100 only
    verify(args.actor, args.device, aux, args.decision)
