"""Frozen Phase-1 Single-Source Contracts for Clash Royale V2 (`train_v2/contracts.py`).

Freezes the interfaces shared by `sim/src/sim_capi_v2.cpp`, `sim/crsim_vecenv_v2.py`
and the `train_cr/` training suite.

Also implements canonical Pure-Actor checkpoint export/load (strictly 0 bytes of Critic/Aux)
and nested-PyTree utilities shared across all modules.

Zero-leakage: never loads opponent bots, privileged opponent state or evaluation assets.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, NamedTuple

import numpy as np

from .schema_v2 import (
    ABI_VERSION_V2,
    A_GATE,
    A_OPTIONS,
    A_SLOTS,
    D_GLOBAL,
    D_PRIV_GLOBAL,
    N_HAND,
    N_TILES,
    SCHEMA_VERSION_V2,
    SLOT_FLAG_BASIC,
    V_CARD,
    V_ENTITY,
)

# ---------------------------------------------------------------------------
# 1. CR-Apex-Funnel-90M Model Configuration Contract
# ---------------------------------------------------------------------------
FFNType = Literal["soft_moe", "swiglu"]


@dataclass(frozen=True)
class ModelV2Config:
    """Complete immutable config for `CR-Apex-Funnel-90M` (Actor + Critic + Aux).

    Flagship default targets:
      - Actor: ~62M total params (~16M active equivalent under Soft-MoE 6E x 6S)
      - Independent Antisymmetric Privileged Critic: ~27.4M params (0 bytes at deployment)
      - 4 Privileged Aux Heads: ~0.6M params (0 bytes at deployment; Single-VJP <= 0.15x)
      - Total training params: ~90M
    """

    # Static prior & residual ID embeddings
    d_card_emb: int = 128
    d_ent_emb: int = 128
    d_prior_hidden: int = 128
    res_id_init_std: float = 0.01
    id_dropout_rate: float = 0.0

    # Stage A: Tactical Pair-Biased Evoformer (5L, d=384, T=64)
    d_tact: int = 384
    n_tact_layers: int = 5
    n_tact_q_heads: int = 6
    n_tact_kv_heads: int = 2
    d_tact_ff: int = 1024
    d_pair: int = 16
    d_pair_raw: int = 20

    # Stage B: Z_2-Equivariant Dual-Timescale FP32 RG-LRU-512
    d_mem: int = 512           # 256 fast + 256 slow (each split L/R for Z_2 equivariance!)
    d_mem_fast: int = 256
    d_mem_slow: int = 256
    tau_fast_min_s: float = 0.5
    tau_fast_max_s: float = 15.0
    tau_slow_min_s: float = 15.0
    tau_slow_max_s: float = 240.0
    decision_hz: float = 4.0
    lambda_log_min: float = -10.5

    # Stage C: Deep Strategic Funnel (6L, d=512, T=24 + 3x Arena Cross-Attn)
    d_strat: int = 512
    n_strat_layers: int = 6
    n_strat_q_heads: int = 8
    n_strat_kv_heads: int = 2
    cross_attn_layers: tuple[int, ...] = (1, 3, 5)
    ffn_type: FFNType = "soft_moe"  # One-click fuse: "soft_moe" | "swiglu"
    moe_n_experts: int = 6
    moe_slots_per_expert: int = 6
    moe_d_ff: int = 768
    dense_d_ff: int = 1536
    n_macro_mixer_layers: int = 1
    macro_mixer_d_ff: int = 1024

    # Stability primitives (Peri-LN + Unit-L2 QK-Norm + Logit SoftCap + Bounded LayerScale)
    attn_logit_softcap: float = 15.0
    policy_logit_softcap: float = 12.0
    layerscale_init: float = 0.05
    layerscale_max: float = 0.50
    qk_norm_scale: float = 6.0

    # Spatial Stem (C=48) & Sparse Full-Res Tile Head (C=128, 20% static bucket)
    spatial_scatter_ch: int = 32
    spatial_stem_ch: int = 48
    spatial_stem_blocks: int = 2
    tile_head_ch: int = 128
    tile_head_blocks: int = 2
    sparse_tile_cap_frac: float = 0.08

    # Independent Antisymmetric Privileged Critic (~27.4M, 0 bytes at deployment)
    critic_d: int = 384
    critic_enc_layers: int = 2
    critic_cross_layers: int = 2
    critic_n_queries: int = 24
    critic_q_heads: int = 6
    critic_kv_heads: int = 2
    critic_d_ff: int = 1024
    critic_bro_blocks: int = 4
    critic_bro_width: int = 1536

    # Dual-horizon 51-bin HL-Gauss + WDL + analytic win_prior residual anchor
    hl_gauss_bins: int = 51
    hl_gauss_vmin: float = -1.5
    hl_gauss_vmax: float = 1.5
    hl_gauss_sigma_ratio: float = 0.75

    # 4 Privileged Aux Heads (training only, Single-VJP boundary clip <= 0.15x)
    aux_hidden: int = 256
    aux_elixir_bins: int = 21
    aux_boundary_clip_ratio: float = 0.15

    # Precision & symmetry
    compute_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    equivariant_rglru: bool = False
    # Stored with both training and deployment artifacts. Legacy exports lack
    # these keys and retain their original observation and network semantics.
    public_queue: bool = False
    candidate_v3: bool = False
    response_v3: bool = False
    # V4 adds the two-horizon action Transformer to a complete public B model.
    # Old sidecars have no such field and must stay on the old inference path.
    planner_v4: bool = False

    def __post_init__(self) -> None:
        if type(self.planner_v4) is not bool:
            raise ValueError("planner_v4 must be a boolean")
        if self.planner_v4 and not (self.public_queue is True and self.candidate_v3 is True
                                    and self.response_v3 is True):
            raise ValueError("planner_v4 requires public_queue, candidate_v3 and response_v3")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cross_attn_layers"] = list(self.cross_attn_layers)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelV2Config":
        d = dict(data)
        if "cross_attn_layers" in d:
            d["cross_attn_layers"] = tuple(int(x) for x in d["cross_attn_layers"])
        return cls(**d)


# Canonical preset configs
FLAGSHIP_90M_CONFIG = ModelV2Config(ffn_type="soft_moe")
FLAGSHIP_SWIGLU_CONFIG = ModelV2Config(ffn_type="swiglu")

# Fast tiny config exercising 100% of V2 code paths (Soft-MoE, RG-LRU, CardField, BroCritic, Aux, 4-chip pmap)
TEST_TINY_CONFIG = ModelV2Config(
    d_card_emb=32,
    d_ent_emb=32,
    d_prior_hidden=32,
    d_tact=64,
    n_tact_layers=1,
    n_tact_q_heads=2,
    n_tact_kv_heads=2,
    d_tact_ff=128,
    d_pair=8,
    d_mem=64,
    d_mem_fast=32,
    d_mem_slow=32,
    d_strat=64,
    n_strat_layers=2,
    n_strat_q_heads=2,
    n_strat_kv_heads=2,
    cross_attn_layers=(1,),
    ffn_type="soft_moe",
    moe_n_experts=2,
    moe_slots_per_expert=2,
    moe_d_ff=64,
    dense_d_ff=128,
    n_macro_mixer_layers=1,
    macro_mixer_d_ff=128,
    spatial_scatter_ch=16,
    spatial_stem_ch=16,
    spatial_stem_blocks=1,
    tile_head_ch=32,
    tile_head_blocks=1,
    sparse_tile_cap_frac=0.50,
    critic_d=64,
    critic_enc_layers=1,
    critic_cross_layers=1,
    critic_n_queries=8,
    critic_q_heads=2,
    critic_kv_heads=2,
    critic_d_ff=128,
    critic_bro_blocks=1,
    critic_bro_width=128,
    aux_hidden=64,
    compute_dtype="float32",
)


# ---------------------------------------------------------------------------
# 2. Model State & Output NamedTuples
# ---------------------------------------------------------------------------
class RGLRUState(NamedTuple):
    """Strict FP32 dual-timescale recurrent state (`Z_2` L/R paired)."""

    h_fast: Any  # [..., d_mem_fast] float32
    h_slow: Any  # [..., d_mem_slow] float32


class ActorOutputs(NamedTuple):
    """Pure Actor forward outputs (strict FP32 policy logits & distilled V_actor)."""

    gate_logits: Any      # [..., 2]   float32 (0=WAIT, 1=ACT)
    option_logits: Any    # [..., 6]   float32 (0..3=HAND[0..3], 4..5=ABILITY[0..1])
    tile_logits: Any      # [..., 576] float32 (conditional on chosen_hand_idx)
    v_actor_hl: Any       # [..., 51]  float32 (distilled public HL-Gauss logits)
    v_actor_wdl: Any      # [..., 3]   float32 (distilled public WDL logits: loss/draw/win)
    v_actor_scalar: Any   # [...]      float32 (expected value in [-1.5, 1.5])
    next_mem: RGLRUState  # Updated FP32 RG-LRU state
    # Internal boundary features exposed for training-only Aux Single-VJP (ignored in deployment)
    mem_fast_out: Any     # [..., d_mem_fast]
    mem_slow_out: Any     # [..., d_mem_slow]
    macro_ctx: Any        # [..., d_strat]
    moe_balance_loss: Any # scalar float32 (0.0 for swiglu)
    # [B,T,15,5,9] public response predictions. No labels enter this tree.
    response_v3: Any = None


class CriticOutputs(NamedTuple):
    """Antisymmetric God-View Privileged Critic outputs (training ONLY)."""

    v_long_hl_logits: Any   # [..., 51] float32 (exact antisymmetric bin logits)
    v_long_wdl_logits: Any  # [..., 3]  float32 (exact antisymmetric [loss, draw, win])
    v_long_scalar: Any      # [...]     float32 = win_prior(s) + E[HL-Gauss_res]
    v_short_hl_logits: Any  # [..., 51] float32 (exact antisymmetric short-horizon bins)
    v_short_scalar: Any     # [...]     float32 = E[HL-Gauss_short]
    win_prior: Any          # [...]     float32 analytic zero-sum anchor in [-1, 1]


class AuxOutputs(NamedTuple):
    """4-way privileged auxiliary head predictions (training ONLY, Single-VJP <= 0.15x)."""

    # Aux-1 (fast track): exact opp elixir 21-bin, opp inflight (exists, cost, x, y), 5s tower HP deltas (6)
    opp_elixir_logits: Any    # [..., 21]
    opp_inflight_pred: Any    # [..., 4]  (logit_exists, cost_norm, x_norm, y_norm)
    tower_delta_5s_pred: Any  # [..., 6]
    # Aux-2 (slow track): opp hidden 4-card hand presence on 8 cycle slots + 124-card deck belief + 8 archetype
    opp_in_hand_logits: Any   # [..., 8]
    opp_deck_logits: Any      # [..., 124]
    opp_archetype_logits: Any # [..., 8]
    # Aux-3 (joint memory): opponent next-play shadow head (will_play, lane_L/R, role_8)
    opp_next_play_logits: Any # [..., 1]
    opp_next_lane_logits: Any # [..., 2]
    opp_next_role_logits: Any # [..., 8]
    # Aux-4 (joint memory): distilled public V_actor (references Actor's v_actor_hl & v_actor_wdl)
    v_actor_hl_logits: Any    # [..., 51]
    v_actor_wdl_logits: Any   # [..., 3]


# ---------------------------------------------------------------------------
# 3. FlatAdamW V2 Nested-PyTree Optimizer Contract (`train_v2/optim_v2.py`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamGroupSpecV2:
    """Disjoint parameter group spec (contiguous slice in flat FP32 buffer)."""

    name: str
    lr: float
    max_grad_norm: float
    weight_decay: float = 1e-4
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8


@dataclass(frozen=True)
class FlatAdamW2Plan:
    """Static contiguous-slice plan for nested PyTree parameters."""

    group_names: tuple[str, ...]
    group_specs: tuple[ParamGroupSpecV2, ...]
    group_slices: tuple[tuple[int, int], ...]  # contiguous [start, end) per group (1x HBM bandwidth!)
    wd_vec: Any                                # [n_params] float32
    lr_mult_vec: Any                           # [n_params] float32
    pack_fn: Callable[[Any], Any]              # nested PyTree -> contiguous 1D FP32 vector
    unpack_fn: Callable[[Any], Any]            # contiguous 1D FP32 vector -> nested PyTree
    n_params: int
    group_param_counts: Mapping[str, int]


class FlatAdamW2State(NamedTuple):
    """Flat 1D FP32 optimizer state + per-group step counters + commit-gated EMAs."""

    theta: Any             # [n_params] float32
    mu: Any                # [n_params] float32 (strict FP32, never BF16!)
    nu: Any                # [n_params] float32 (strict FP32, never BF16!)
    counts: Any            # [n_groups] int32
    ema: Any               # [n_params] float32
    deploy_ema: Any        # [n_params] float32
    deploy_ema_steps: Any  # () int32 (rolled back properly on rollback!)


# ---------------------------------------------------------------------------
# 4. Deck Corpus & DeckBuilder-Net Contracts (`train_v2/deck_builder_v2.py`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DeckSpecV2:
    """One complete 8-card deck configuration (matches `CrSimV2DeckSpec` in C-ABI)."""

    card_ids: tuple[int, ...]         # 8 unique base V2 card IDs in [1..124]
    slot_flags: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)  # 0=Basic, 1=Evo, 2=Hero
    tower_troop_idx: int = 0          # 0=Princess, 1=Cannon, 2=DaggerDuchess, 3=Chef
    card_level: int = 11
    king_level: int = 11
    is_modern: bool = False
    archetype_id: int = 0             # 0..7 archetype bucket for 2D-PFSP
    deck_id: str = ""
    avg_elixir: float = 0.0

    def to_c_fields(self) -> tuple[list[int], list[int], int, int, int, int]:
        return (
            [int(x) for x in self.card_ids],
            [int(x) for x in self.slot_flags],
            int(self.tower_troop_idx),
            int(self.card_level),
            int(self.king_level),
            1 if self.is_modern else 0,
        )


DECK_ARCHETYPE_NAMES: tuple[str, ...] = (
    "fast_cycle",       # 0: avg <= 3.1
    "siege",            # 1: Xbow / Mortar
    "heavy_beatdown",   # 2: Golem / LavaHound / ElectroGiant / Giant / GoblinGiant / ElixirGolem
    "bridge_spam",      # 3: BattleRam / RamRider / Bandit / Ghost / Pekka / MegaKnight
    "spell_bait",       # 4: GoblinBarrel / Princess / SkeletonBarrel / Wallbreakers
    "graveyard_miner",  # 5: Graveyard / Miner / GoblinDrill
    "air_balloon",      # 6: Balloon / LavaLoon
    "control_hybrid",   # 7: General control / mid-range / mixed
)
N_DECK_ARCHETYPES: int = len(DECK_ARCHETYPE_NAMES)


@dataclass(frozen=True)
class DeckBuilderConfig:
    """~2M Pure-JAX Set-Transformer `DeckBuilder-Net` configuration."""

    n_base_cards: int = 124
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 768
    d_static: int = 64
    max_evo_slots: int = 2
    max_hero_slots: int = 2
    kl_anchor_beta: float = 0.35  # Hour 12+ online RL coevolution KL anchor (matches 7-step deck_logp scale)


# ---------------------------------------------------------------------------
# 5. League V2 & 4-Chip / 2+2 Dual-Main Training Config Contract
# ---------------------------------------------------------------------------
TopologyMode = Literal["dp4", "dual_2x2"]


@dataclass(frozen=True)
class LeagueV2Config:
    """Dynamic 4-chip topology & 32-slot 2D-PFSP + Restricted Nash + Exploiter config."""

    topology_switch_hours: float = 6.0      # Hour 0-6: dp4; Hour 6+: dual_2x2
    pool_max_slots: int = 32
    sliding_ring_live: int = 2              # 2 live peer slots (A <-> B)
    sliding_ring_milestones: int = 6        # 6 milestone peer slots
    peer_sync_interval_updates: int = 25
    milestone_promote_updates: int = 120
    # Match mix in 2+2 mode: 25% live A vs B + 35% SP + 30% 2D-PFSP/Nash + 10% Exploiter
    frac_live_ab: float = 0.25
    frac_self_play: float = 0.35
    frac_pfsp_nash: float = 0.30
    frac_exploiter: float = 0.10
    # Sharp temperature opponent sampling: 25% argmax / 50% T in [0.35, 0.55] / 25% T=1.0
    opp_temp_argmax_prob: float = 0.25
    opp_temp_sharp_prob: float = 0.50
    opp_temp_sharp_lo: float = 0.35
    opp_temp_sharp_hi: float = 0.55
    # Cross-play refresh interval for real Restricted Nash payoff matrix
    cross_play_interval_updates: int = 100
    cross_play_games_per_pair: int = 8
    # Exploiter cadence & graduation gate
    exploiter_interval_hours: float = 6.0
    exploiter_min_eval_games: int = 256
    exploiter_min_winrate: float = 0.58


@dataclass(frozen=True)
class TrainV2Config:
    """End-to-end pure-JAX 4-chip V2 training configuration."""

    # Rollout & batching (4 Hz, seq_len=256 = 64s memory, PPO E=1 fresh-online)
    num_envs_per_chip: int = 64
    decision_ticks: int = 5                 # 4 Hz
    seq_len: int = 256                      # 64 seconds at 4 Hz
    rollout_chunks_per_update: int = 1
    ppo_epochs: int = 1                     # Fresh-online E=1
    num_minibatches: int = 4
    ppg_interval_updates: int = 16          # 1 KL-anchored PPG aux phase every 16 PPO updates
    ppg_kl_coef: float = 1.0
    mirror_episode_prob: float = 0.50       # 50% on-policy full-episode exact X-mirror
    double_buffer_env: bool = True

    # Decoupled GAE + Dual-horizon value
    gamma_long: float = 0.9995
    gamma_short: float = 0.985
    policy_lambda: float = 0.95
    value_lambda: float = 0.97
    short_adv_weight_start: float = 0.35
    short_adv_weight_end: float = 0.05

    # Split-head PPO clipping, KL gates & adaptive log(n_legal) entropy
    clip_eps: float = 0.20
    kl_gate_limit: float = 0.015
    kl_opt_limit: float = 0.030
    kl_tile_limit: float = 0.045
    target_ent_gate_frac: float = 0.20      # CR-V2-B12: 4 Hz optimal Gate entropy (~0.18-0.24; 0.45 caused runaway)
    target_ent_opt_frac: float = 0.22       # CR-V2-B12: 4 Hz optimal Option entropy (~0.18-0.26)
    target_ent_tile_frac: float = 0.22
    ent_ability_floor_coef: float = 0.01    # Independent entropy protection for ready abilities
    ent_lr: float = 1e-2
    ent_coef_min: float = 1e-4
    ent_coef_max: float = 0.015             # CR-V2-B12: hard ceiling so entropy bonus never overpowers pg_gate
    vf_long_coef: float = 0.50
    vf_short_coef: float = 0.25
    aux_loss_coef: float = 0.20
    moe_balance_coef: float = 0.01

    # Optimizer & EMA / Soup
    lr_actor: float = 1.0e-4
    lr_critic: float = 3.0e-4
    lr_aux: float = 3.0e-4
    weight_decay: float = 1e-4
    max_grad_norm_actor: float = 0.5
    max_grad_norm_critic: float = 1.0
    max_grad_norm_aux: float = 0.5
    ema_decay: float = 0.95                 # Outer-update EMA (half-life ~14 updates ~5m; CR-V2-B04)
    deploy_ema_decay: float = 0.97          # Outer-update deploy EMA (half-life ~23 updates ~8m; CR-V2-B04)
    soup_window: int = 4

    # Adaptive Batch Scaling (ABS)
    abs_enabled: bool = True
    abs_min_grad_accum: int = 1
    abs_max_grad_accum: int = 4

    # Runtime / Spot / GCS / Health Monitoring (`labkit.health`, TRN-10)
    local_jax_cache_dir: str = "/tmp/jax_cache"
    gcs_run_prefix: str = ""
    gcs_xla_cache_prefix: str = ""
    checkpoint_interval_updates: int = 25
    pure_actor_export_interval_updates: int = 25
    health_check_interval_updates: int = 10
    health_strict: bool = False
    seed: int = 20261210


# ---------------------------------------------------------------------------
# 6. Nested PyTree Helpers & Pure-Actor (0-Byte Critic/Aux) Export Contract
# ---------------------------------------------------------------------------
PURE_ACTOR_FORMAT_VERSION: str = "cr_v2_pure_actor_v1"
FORBIDDEN_ACTOR_EXPORT_PREFIXES: tuple[str, ...] = ("critic", "aux", "opt_state")


def flatten_nested_dict(tree: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    """Flatten an arbitrary nested dict/list/tuple PyTree into `'a/b/0/w' -> ndarray`."""
    flat: dict[str, np.ndarray] = {}

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k in sorted(node.keys(), key=str):
                nxt = f"{path}/{k}" if path else str(k)
                _walk(node[k], nxt)
        elif isinstance(node, (list, tuple)):
            for i, item in enumerate(node):
                nxt = f"{path}/{i}" if path else str(i)
                _walk(item, nxt)
        else:
            flat[path] = np.asarray(node)

    _walk(tree, prefix)
    return flat


def unflatten_nested_dict(flat: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct nested dict/list structure from slash-separated keys produced by `flatten_nested_dict`."""
    root: dict[str, Any] = {}
    for full_key in sorted(flat.keys()):
        parts = full_key.split("/")
        cur: Any = root
        for part in parts[:-1]:
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = np.asarray(flat[full_key])

    def _maybe_list(node: Any) -> Any:
        if not isinstance(node, dict) or not node:
            return node
        converted = {k: _maybe_list(v) for k, v in node.items()}
        if all(k.isdigit() for k in converted):
            idxs = sorted(int(k) for k in converted)
            if idxs == list(range(len(idxs))):
                return [converted[str(i)] for i in idxs]
        return converted

    return _maybe_list(root)


def count_params(tree: Any) -> int:
    """Count total scalar parameters in any nested PyTree of NumPy/JAX arrays."""
    if isinstance(tree, Mapping):
        return sum(count_params(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(count_params(v) for v in tree)
    return int(np.asarray(tree).size)


def param_hash_v2(tree: Mapping[str, Any]) -> str:
    """Deterministic 16-hex SHA-256 hash over FP32 leaves of a nested PyTree."""
    flat = flatten_nested_dict(tree)
    h = hashlib.sha256()
    for k in sorted(flat.keys()):
        arr = np.ascontiguousarray(np.asarray(flat[k], dtype=np.float32))
        h.update(f"{k}\x00{arr.shape}\x00".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def assert_pure_actor_only(actor_params: Mapping[str, Any]) -> None:
    """Fail-closed check guaranteeing 0 bytes of Critic or Aux exist in exported Actor params."""
    flat = flatten_nested_dict(actor_params)
    if not flat:
        raise ValueError("Cannot export empty actor_params")
    for k in flat:
        low = k.lower()
        for bad in FORBIDDEN_ACTOR_EXPORT_PREFIXES:
            if low == bad or low.startswith(f"{bad}/") or f"/{bad}/" in low:
                raise ValueError(
                    f"Pure-Actor export violation: forbidden non-actor key {k!r} found!"
                )


def _atomic_write_file(dst: Path, write_fn: Callable[[Any], None]) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("wb") as fp:
            write_fn(fp)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dst


def _check_candidate_layout(flat: Mapping[str, Any], cfg: ModelV2Config) -> None:
    """A stripped head or mismatched sidecar must not silently score as V2."""
    present = any(k.startswith("candidate_v3/") for k in flat)
    if present != cfg.candidate_v3:
        raise ValueError("candidate_v3 flag does not match the exported actor tree")
    response = any(k.startswith("candidate_v3/rsp_") for k in flat)
    if response != cfg.response_v3 or (response and not cfg.public_queue):
        raise ValueError("response_v3 requires a matching head and public queue")
    has_planner = any(k.startswith("candidate_v3/p4_") for k in flat)
    if has_planner != cfg.planner_v4:
        raise ValueError("planner_v4 flag does not match the exported actor tree")


def export_pure_actor_checkpoint(
    npz_path: str | Path,
    actor_params: Mapping[str, Any],
    model_cfg: ModelV2Config,
    schema_sha256: str,
    *,
    dtype: Any = np.float32,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Atomically export PURE Actor weights (strictly 0 bytes of Critic/Aux) + sidecar JSON manifest."""
    # Accept either `params['actor']` directly or full `params` containing `'actor'`
    if "actor" in actor_params and ("critic" in actor_params or "aux" in actor_params):
        actor_only = actor_params["actor"]
    else:
        actor_only = actor_params
    assert_pure_actor_only(actor_only)

    flat = flatten_nested_dict(actor_only)
    _check_candidate_layout(flat, model_cfg)
    # ascontiguousarray promotes scalars to length-one vectors. Preserve ranks
    # so exported and in-training actors have the same PyTree leaf shapes.
    cast_flat = {k: np.asarray(v, dtype=dtype, order="C") for k, v in flat.items()}
    actor_n = sum(int(a.size) for a in cast_flat.values())
    actor_h = param_hash_v2(cast_flat)

    dst_npz = Path(npz_path)
    if dst_npz.suffix != ".npz":
        dst_npz = dst_npz.with_suffix(".npz")
    dst_json = dst_npz.with_suffix(".json")

    manifest: dict[str, Any] = {
        "format": PURE_ACTOR_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION_V2,
        "abi_version": ABI_VERSION_V2,
        "schema_sha256": str(schema_sha256),
        "actor_param_count": int(actor_n),
        "critic_param_count": 0,
        "aux_param_count": 0,
        "actor_hash16": actor_h,
        "dtype": str(np.dtype(dtype)),
        "model_cfg": model_cfg.to_dict(),
        "metadata": dict(metadata or {}),
    }

    _atomic_write_file(dst_npz, lambda fp: np.savez(fp, **cast_flat))
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_file(dst_json, lambda fp: fp.write(manifest_bytes))
    return dst_npz, dst_json, manifest


def load_pure_actor_checkpoint(
    npz_path: str | Path,
    *,
    expected_schema_sha256: str | None = None,
    as_jax: bool = False,
) -> tuple[dict[str, Any], ModelV2Config, dict[str, Any]]:
    """Load a pure-Actor checkpoint independently of Critic/Aux and verify schema & 0-Critic invariant."""
    dst_npz = Path(npz_path)
    if dst_npz.suffix != ".npz":
        dst_npz = dst_npz.with_suffix(".npz")
    dst_json = dst_npz.with_suffix(".json")
    if not dst_npz.is_file() or not dst_json.is_file():
        raise FileNotFoundError(f"Pure-Actor checkpoint files missing: {dst_npz} / {dst_json}")

    manifest = json.loads(dst_json.read_text(encoding="utf-8"))
    if manifest.get("format") != PURE_ACTOR_FORMAT_VERSION:
        raise ValueError(f"Unsupported pure-actor format: {manifest.get('format')!r}")
    if int(manifest.get("critic_param_count", -1)) != 0 or int(manifest.get("aux_param_count", -1)) != 0:
        raise ValueError("Pure-Actor manifest reports non-zero critic/aux bytes!")
    if expected_schema_sha256 and manifest.get("schema_sha256") != expected_schema_sha256:
        raise ValueError(
            f"Schema SHA-256 mismatch: expected={expected_schema_sha256} vs ckpt={manifest.get('schema_sha256')}"
        )

    with np.load(dst_npz, allow_pickle=False) as z:
        raw_flat = {k: np.array(z[k]) for k in z.files}
    assert_pure_actor_only(raw_flat)
    expected_h = str(manifest.get("actor_hash16") or "").strip()
    if expected_h:
        actual_h = param_hash_v2(raw_flat)
        if actual_h != expected_h:
            raise ValueError(
                f"Pure-Actor hash mismatch between {dst_npz.name} and {dst_json.name}: "
                f"actual={actual_h} != manifest={expected_h}"
            )
    # Legacy pure exports (including P0) promoted only the router scalars.
    # Verify the on-disk payload above before normalizing the in-memory shape.
    for key, arr in raw_flat.items():
        if key.endswith("/ff/router_scale") and arr.shape == (1,):
            raw_flat[key] = arr.reshape(())
    actor_params = unflatten_nested_dict(raw_flat)
    model_cfg = ModelV2Config.from_dict(manifest["model_cfg"])
    _check_candidate_layout(raw_flat, model_cfg)

    if as_jax:
        import jax
        import jax.numpy as jnp
        actor_params = jax.tree_util.tree_map(lambda a: jnp.asarray(a), actor_params)
    return actor_params, model_cfg, manifest
