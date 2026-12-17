"""Immutable CR-Clean model and wire geometry. No runtime, RNG or accelerator on import."""
from __future__ import annotations

from dataclasses import dataclass

SCHEMA_MAJOR, SCHEMA_MINOR = 4, 2
ACTOR_FORMAT = "cr_clean_7way_v1"
STRIDE_U32 = 3712
NUM_CHIPS, ENVS_PER_CHIP, SEATS_PER_ENV = 4, 128, 2
SEATS_PER_CHIP = SEATS_PER_ENV * ENVS_PER_CHIP
SP_ENVS_PER_CHIP = ENVS_PER_CHIP // 2
LEARNERS_PER_CHIP = ENVS_PER_CHIP + SP_ENVS_PER_CHIP
FROZEN_PER_CHIP = SEATS_PER_CHIP - LEARNERS_PER_CHIP
ROLLOUT_TICKS, ACTOR_MACRO_TICKS, DECISION_TICKS = 128, 16, 5
BOARD_H, BOARD_W, N_TILES = 32, 18, 576
ORACLE_U32_PER_SEAT, ORACLE_U32_PER_CARD = 9216, 2304
N_ECON = 20
N_TVAL = 4
DEFAULT_PROFILE = "apex_18m_7way"
PROFILES = (DEFAULT_PROFILE, "apex_20m_7way")


@dataclass(frozen=True)
class ModelConfig:
    name: str = DEFAULT_PROFILE
    n_ent: int = 48
    n_dec: int = 24
    n_recent: int = 16
    n_aux_xy: int = 30
    n_coarse: int = 12
    d_ent: int = 512
    ent_layers: int = 3
    ent_heads: int = 4
    ent_ff: int = 1024
    grid_c: int = 256
    grid_blocks_per_ex: int = 1
    grid_ff_mult: int = 2
    d_plan: int = 512
    plan_layers: int = 2
    plan_heads: int = 4
    plan_ff: int = 1280
    c_tile: int = 32
    c_cf: int = 16
    use_fine_sym_dw: bool = True
    cap_act: float = 8.0
    cap_tile: float = 10.0
    crit_n_tok: int = 80
    crit_d: int = 256
    crit_layers: int = 2
    crit_heads: int = 2
    crit_ff: int = 768
    crit_bro_blocks: int = 3
    crit_bro_w: int = 768
    crit_mode: str = "duallane"
    bf16_act: bool = True

    @property
    def profile(self) -> str:
        return self.name


def make_cfg(profile: str = DEFAULT_PROFILE, crit_mode: str = "duallane",
             crit_layers: int = 2) -> ModelConfig:
    if crit_mode not in ("duallane", "pair12") or crit_layers not in (2, 3):
        raise ValueError("Unknown critic configuration")
    profiles = {
        DEFAULT_PROFILE: {},
        "apex_20m_7way": dict(ent_layers=4),
        "cpu_smoke": dict(d_ent=32, ent_heads=2, ent_ff=64, grid_c=32,
                          d_plan=32, plan_heads=2, plan_ff=64, c_tile=16,
                          crit_d=32, crit_ff=64, crit_bro_w=64, bf16_act=False),
    }
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}")
    return ModelConfig(name=profile, crit_mode=crit_mode, crit_layers=crit_layers,
                       **profiles[profile])


CFG = make_cfg()
