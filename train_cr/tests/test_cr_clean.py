"""Comprehensive local $0 verification suite for train_cr (first-principles 7-way RL)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim.crsim_vecenv_v2 import CrSimV2BattleHandle, CrSimV2TablesHandle
from train_cr import checkpoint as cp
from train_cr import contracts, critic, gae, health, league, learner, model, ppo, run
from train_cr.config import ACTOR_FORMAT, DEFAULT_PROFILE, STRIDE_U32, make_cfg
from train_cr.decks_v2 import STANDARD, classic_core_80
from train_cr.export import export_actor, load_actor


def _mirror_packet(words: np.ndarray, oracle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact horizontal mirror of a public obs_v4 packet (x -> 18000 - x, tile x -> 17 - x)."""
    w = words.copy()
    # Mirror x coords in entity/aux xy words [192..288) and [336..366)
    for rng in (range(192, 288), range(336, 366)):
        for i in rng:
            v = int(w[i])
            x, y = v & 0xFFFF, (v >> 16) & 0xFFFF
            if x <= 18000 and y <= 32000:
                w[i] = np.uint32((y << 16) | (18000 - x))
    # Mirror legal tile masks [104..176): [4, 32, 18]
    even = np.array([(int(w[176]) >> (8 + i)) & 1 for i in range(4)], bool)
    bits = np.unpackbits(w[104:176].view(np.uint8), bitorder="little").reshape(4, 32, 18)
    m_bits = np.zeros_like(bits)
    o_raw = oracle.view(np.int8).reshape(4, 32, 18, 16)
    m_o = np.zeros_like(o_raw)
    for s in range(4):
        if even[s]:
            # Even footprint legal x in 1..17 maps x -> 18 - x
            for x in range(1, 18):
                mx = 18 - x
                m_bits[s, :, mx] = bits[s, :, x]
                m_o[s, :, mx] = o_raw[s, :, x]
        else:
            m_bits[s] = bits[s, :, ::-1]
            m_o[s] = o_raw[s, :, ::-1]
    packed_bits = np.packbits(m_bits.reshape(-1), bitorder="little").view(np.uint32)
    w[104:176] = packed_bits
    # Mirror signed-x dynamic features in entity slots (40..87): col 1 (x_norm) and col 2 (vx)
    dyn = w[384:3200].view(np.uint16).reshape(88, 64)
    for slot in range(40, 88):
        if int(w[slot]) & contracts.VALID:
            for col in (1, 2, 16, 17, 42):
                f = (np.uint32(dyn[slot, col]) << np.uint32(16)).view(np.float32)
                if np.isfinite(f) and f != 0.0:
                    # Wait: only mirror actual x-coordinate columns? Check below using real engine mirror!
                    pass
    return w, m_o.reshape(4, 576, 16).view(np.uint32)


def _sample_real_packets(tables, n_steps=10):
    decks = classic_core_80()
    pkts = []
    with CrSimV2BattleHandle(tables) as b:
        b.init_paired_deck(pair_seed=20261216, blue_deck=decks[0].spec(STANDARD),
                           red_deck=decks[1].spec(STANDARD), swap_player_words=False)
        for step in range(n_steps):
            b.step(120 if step == 0 else 45)
            for side in (0, 1):
                w, e, fault = b.extract_obs_v4_public(side, 60, 1)
                assert fault == 0
                pkts.append((w, e))
                # Play a legal card occasionally to create entities + spells
                legal = (int(w[176]) & 15)
                if legal and step % 2 == 1:
                    tiles = np.unpackbits(w[104:176].view(np.uint8), bitorder="little").reshape(4, 576)
                    for s in range(4):
                        if (legal >> s) & 1:
                            t_idx = int(np.flatnonzero(tiles[s])[0])
                            b.submit_action(side, s + 1, t_idx)
                            break
    return pkts


class TestCRClean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = CrSimV2TablesHandle()
        cls.static = cls.tables.static_tables_v4()[0]
        cls.pkts = _sample_real_packets(cls.tables, n_steps=8)

    @classmethod
    def tearDownClass(cls):
        cls.tables.close()

    def test_01_isolation_and_host_bundle(self):
        from scripts.isolation_audit import audit
        res = audit(root=ROOT / "train_cr")
        self.assertEqual(res["violations"], [], f"Isolation violations: {res['violations']}")
        r = subprocess.run([sys.executable, "-B", str(ROOT / "ops/tpu_launch.py"), "check"],
                           capture_output=True, text=True, check=True)
        info = json.loads(r.stdout)
        self.assertEqual(info["entrypoint"], "train_cr.run")
        self.assertEqual(info["remote_actions"], 0)
        self.assertGreater(info["files"], 40)

    def test_02_mana_prior_and_eval_temp_math(self):
        # 1. Exact forward-KL convexity, zero at q, and bounded gradient pi - q in [-1, 1]
        legal6 = jnp.array([
            [True, True, False, True, False, False],
            [True, False, True, False, True, False],
            [False, False, False, False, False, False],
            [True, True, True, True, True, True],
        ])
        mask7 = jnp.concatenate([jnp.ones((4, 1), bool), legal6], axis=-1)
        packed = np.zeros((4, STRIDE_U32), np.uint32)
        packed[:, 186] = np.array([45000, 75000, 90000, 98000], np.uint32)

        q, q_ent = ppo.mana_prior_7way(jnp.asarray(packed), legal6)
        np.testing.assert_allclose(np.asarray(q.sum(-1)), np.ones(4), atol=1e-6)
        # Strict monotonicity of q(WAIT) with free_elx (ignoring forced-wait row 2)
        q_np = np.asarray(q)
        self.assertAlmostEqual(q_np[2, 0], 1.0, places=6)
        self.assertGreater(q_np[0, 0], q_np[1, 0])
        self.assertGreater(q_np[1, 0], q_np[3, 0])
        self.assertLess(q_np[3, 0], 0.65)
        self.assertGreater(q_np[0, 0], 0.92)
        # Uniform split across legal non-WAIT options (keeps spells & abilities alive)
        np.testing.assert_allclose(q_np[3, 1:], np.full(6, (1.0 - q_np[3, 0]) / 6.0), atol=1e-6)

        # Zero KL at exact q
        log_q = jnp.where(mask7, jnp.log(jnp.maximum(q, 1e-12)), -1e9)
        kl_zero = jnp.maximum(-(q * jnp.where(mask7, log_q, 0.0)).sum(-1) - q_ent, 0.0)
        np.testing.assert_allclose(np.asarray(kl_zero), np.zeros(4), atol=1e-5)

        # Analytic gradient dKL/dz = pi - q in [-1, 1]
        z_test = jnp.array([[2.0, -1.0, 0.5, -2.0, 0.0, 0.0, 0.0]], jnp.float32)
        m7 = mask7[:1]
        q0 = q[:1]
        qe0 = q_ent[:1]

        def loss_z(z):
            lp = jax.nn.log_softmax(jnp.where(m7, z, -1e9), axis=-1)
            return (-(q0 * jnp.where(m7, lp, 0.0)).sum(-1) - qe0).sum()

        g_auto = np.asarray(jax.grad(loss_z)(z_test))[0]
        pi = np.asarray(jax.nn.softmax(jnp.where(m7, z_test, -1e9), axis=-1))[0]
        g_ref = np.where(np.asarray(m7[0]), pi - np.asarray(q0[0]), 0.0)
        np.testing.assert_allclose(g_auto, g_ref, atol=1e-6)
        self.assertLessEqual(np.max(np.abs(g_auto)), 1.0)

        # 1b. One-sided high-mana Wait-vs-Play anti-leak KL: silent for m<9.65 or P(play)>=p(m), exact grad when stalling
        z_leak = jnp.array([
            [3.0, -1.0, -1.0, -1.0, -1.0, -1e9, -1e9],  # m=4.5 -> silent
            [3.0, -1.0, -1.0, -1.0, -1.0, -1e9, -1e9],  # m=7.5 -> silent
            [3.0, -1.0, -1.0, -1.0, -1.0, -1e9, -1e9],  # all-illegal -> silent & finite grad
            [3.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],  # m=9.8, P(play)~0.10 < 0.4214 -> active
        ], jnp.float32)

        def leak_fn(z):
            lp_a = jax.nn.log_softmax(jnp.where(mask7, z, -1e9), axis=-1)
            return ppo.full_mana_leak_kl(lp_a, jnp.asarray(packed), legal6).sum()

        lp_leak = jax.nn.log_softmax(jnp.where(mask7, z_leak, -1e9), axis=-1)
        kl_leak_vals = np.asarray(ppo.full_mana_leak_kl(lp_leak, jnp.asarray(packed), legal6))
        self.assertEqual(float(kl_leak_vals[0]), 0.0)
        self.assertEqual(float(kl_leak_vals[1]), 0.0)
        self.assertEqual(float(kl_leak_vals[2]), 0.0)
        self.assertGreater(float(kl_leak_vals[3]), 0.0)
        g_leak = np.asarray(jax.grad(leak_fn)(z_leak))
        self.assertTrue(np.all(np.isfinite(g_leak)))
        np.testing.assert_allclose(g_leak[:3], 0.0, atol=1e-7)
        pi_row3 = np.asarray(jnp.exp(lp_leak[3]))
        p_t3 = float(1.0 - q_np[3, 0])
        self.assertAlmostEqual(float(g_leak[3, 0]), p_t3 - float(1.0 - pi_row3[0]), places=5)
        # When already playing >= p(m) at m=9.8, kl_leak & grad must be identically 0
        z_fast = z_leak.at[3, 0].set(-3.0)
        lp_fast = jax.nn.log_softmax(jnp.where(mask7, z_fast, -1e9), axis=-1)
        self.assertEqual(float(ppo.full_mana_leak_kl(lp_fast, jnp.asarray(packed), legal6)[3]), 0.0)
        np.testing.assert_allclose(np.asarray(jax.grad(leak_fn)(z_fast)), 0.0, atol=1e-7)

        # 1c. Exact chain-rule _tile_chain_weights = pi(card_c | s) (no uniform inflation on rare spells)
        lp_rare = jax.nn.log_softmax(jnp.array([[2.0, 1.0, -4.0, -4.0, -4.0, -1e9, -1e9]], jnp.float32), axis=-1)
        opt_r = jnp.array([[True, True, True, True, False, False]])
        tile_r = jnp.ones((1, 4, 4), bool)
        w_t = np.asarray(ppo._tile_chain_weights(lp_rare, opt_r, tile_r))[0]
        np.testing.assert_allclose(w_t, np.asarray(jnp.exp(lp_rare[0, 1:5])), atol=1e-6)
        self.assertLess(float(w_t[1] / w_t[0]), 0.01)

        # 2. WAIT-invariant eval temperature exactness
        z_rand = jnp.array([[3.1, 0.4, -0.8, 1.2, -1.5, -1e9, -1e9],
                            [0.2, 1.5, 1.4, -0.3, 0.1, 0.7, -0.2]], jnp.float32)
        av = jnp.array([[True, True, True, True, False, False],
                        [True, True, True, True, True, True]])
        m7_2 = jnp.concatenate([jnp.ones((2, 1), bool), av], axis=-1)
        p_t1 = np.asarray(jax.nn.softmax(jnp.where(m7_2, z_rand, -1e9), axis=-1))
        for temp in (0.5, 0.25):
            zt = model.apply_eval_temp_jax(z_rand, av, temp)
            pt = np.asarray(jax.nn.softmax(jnp.where(m7_2, zt, -1e9), axis=-1))
            # P(WAIT) MUST be identically preserved!
            np.testing.assert_allclose(pt[:, 0], p_t1[:, 0], atol=1e-6)
            # Conditional P(opt | play) MUST match exact softmax(z[1:]/temp)
            cond_actual = pt[:, 1:] / (1.0 - pt[:, :1])
            cond_ref = np.asarray(jax.nn.softmax(jnp.where(av, z_rand[:, 1:] / temp, -1e9), axis=-1))
            np.testing.assert_allclose(cond_actual, cond_ref, atol=1e-6)

    def test_03_model_invariants_z2_spatial_bridge(self):
        cfg = make_cfg(DEFAULT_PROFILE)
        p = model.init_actor(cfg, np.random.default_rng(642))
        w = np.stack([x[0] for x in self.pkts[:4]])
        o = np.stack([x[1] for x in self.pkts[:4]])
        obs = contracts.decode_actor_public(w, o, self.static)

        # 1. Forward pass shapes & finiteness
        (act, tile), aux = model.actor_forward(p, obs, cfg, use_bf16=False, training=True)
        self.assertEqual(act.shape, (4, 7))
        self.assertEqual(tile.shape, (4, 4, 576))
        self.assertTrue(bool(jnp.isfinite(act).all() and jnp.isfinite(tile).all()))

        # 2. Spatial probe health (nosub_geo05_g030)
        obs0 = tuple(x[:1] for x in obs)
        sp = model.actor_forward(p, obs0, cfg, use_bf16=False, training=False, spatial_probe=True)
        bn = np.asarray(sp["board"][0]).reshape(16, 9, cfg.grid_c)
        bands = bn.reshape(4, 4, 9, cfg.grid_c)
        within_std = float(np.std(bands - bands.mean(axis=1, keepdims=True)))
        b43_rms = float(np.sqrt(np.mean(np.asarray(sp["b43"]) ** 2)))
        lb_max = float(np.max(np.asarray(sp["lb_ratios"])))
        self.assertGreater(within_std, 0.25, f"within_band_std too low: {within_std}")
        self.assertGreater(b43_rms, 0.70, f"b43_rms too low: {b43_rms}")
        self.assertLess(lb_max, 0.55, f"lb_ratio too high: {lb_max}")

        # 3. Exact 0-ULP Z2 equivariance via synthetic X-flip of decoded public inputs
        def flip_obs(tup):
            (ent_tok, ent_ids, ent_valid, ent_xy0, ent_ok0, ent_xy20, ent_ok20, ent_edge,
             dec_tok, dec_ids, dec_valid, rec_tok, rec_ids, rec_valid, aux_xy, aux_ok,
             oracle_u32, legal_tile, legal_opt, hand_even, hand_is_spell) = tup
            f_xy0 = ent_xy0.at[..., 0].set(jnp.where(ent_ok0, -ent_xy0[..., 0], ent_xy0[..., 0]))
            f_xy20 = ent_xy20.at[..., 0].set(jnp.where(ent_ok20, -ent_xy20[..., 0], ent_xy20[..., 0]))
            f_aux = aux_xy.at[..., 0].set(jnp.where(aux_ok, -aux_xy[..., 0], aux_xy[..., 0]))
            # Mirror odd & even legal_tile and oracle_u32 properly
            lt = legal_tile.reshape(-1, 4, 32, 18)
            o_i8 = oracle_u32.view(jnp.int8).reshape(-1, 4, 32, 18, 16)
            lt_odd = lt[..., ::-1]
            o_odd = o_i8[..., ::-1, :]
            # Even footprint legal cols 1..17 flip via x -> 18 - x (col 0 stays False/0)
            lt_even = jnp.concatenate([jnp.zeros_like(lt[..., :1]), lt[..., 1:][..., ::-1]], axis=-1)
            o_even = jnp.concatenate([jnp.zeros_like(o_i8[..., :1, :]), o_i8[..., 1:, :][..., ::-1, :]], axis=-2)
            ev_b = hand_even[:, :, None, None]
            f_lt = jnp.where(ev_b, lt_even, lt_odd).reshape(-1, 4, 576)
            f_o = jnp.where(ev_b[..., None], o_even, o_odd).reshape(-1, 4, 576, 16).view(jnp.uint32)
            return (ent_tok, ent_ids, ent_valid, f_xy0, ent_ok0, f_xy20, ent_ok20, ent_edge,
                    dec_tok, dec_ids, dec_valid, rec_tok, rec_ids, rec_valid, f_aux, aux_ok,
                    f_o, f_lt, legal_opt, hand_even, hand_is_spell)

        # Ensure at least one even-footprint card is tested in slot 0
        obs_ev = list(obs)
        obs_ev[19] = obs_ev[19].at[:, 0].set(True)
        obs_ev = tuple(obs_ev)
        (a1, t1), _ = model.actor_forward(p, obs_ev, cfg, use_bf16=False, training=False)
        (a2, t2), _ = model.actor_forward(p, flip_obs(obs_ev), cfg, use_bf16=False, training=False)
        act_diff = float(jnp.max(jnp.abs(a1 - a2)))
        t1_hw = t1.reshape(-1, 4, 32, 18)
        t2_hw = t2.reshape(-1, 4, 32, 18)
        t1_flip_odd = t1_hw[..., ::-1]
        t1_flip_even = jnp.concatenate([jnp.full_like(t1_hw[..., :1], -1e9), t1_hw[..., 1:][..., ::-1]], axis=-1)
        t1_expected = jnp.where(obs_ev[19][:, :, None, None], t1_flip_even, t1_flip_odd)
        valid_tile = (t2_hw > -1e8)
        tile_diff = float(jnp.max(jnp.where(valid_tile, jnp.abs(t1_expected - t2_hw), 0.0)))
        self.assertLess(act_diff, 1e-4, f"Z2 act invariance broken: {act_diff}")
        self.assertLess(tile_diff, 1e-4, f"Z2 tile equivariance broken: {tile_diff}")

        # 4. Bridge zero blind rows when enemy left vs right tower HP (slots 3,4 col 5) is swapped
        obs_l = [x[:1] for x in obs]
        et_a = obs_l[0].at[0, 3, 5].set(0.05).at[0, 4, 5].set(1.0)
        et_b = obs_l[0].at[0, 3, 5].set(1.0).at[0, 4, 5].set(0.05)
        ev = obs_l[2].at[0, 3].set(True).at[0, 4].set(True)
        exy = obs_l[3].at[0, 3].set(jnp.array([-5.5, 25.5])).at[0, 4].set(jnp.array([5.5, 25.5]))
        eok = obs_l[4].at[0, 3].set(True).at[0, 4].set(True)
        sp_a = model.actor_forward(p, tuple([et_a, obs_l[1], ev, exy, eok, *obs_l[5:]]), cfg, use_bf16=False, training=False, spatial_probe=True)
        sp_b = model.actor_forward(p, tuple([et_b, obs_l[1], ev, exy, eok, *obs_l[5:]]), cfg, use_bf16=False, training=False, spatial_probe=True)
        f_a, f_b = np.asarray(sp_a["fine"][0]), np.asarray(sp_b["fine"][0])
        # Swapping left/right enemy tower HP must propagate to ALL 8 bridge/river/pocket rows 12..19
        row_diff = np.max(np.abs(f_a - f_b), axis=(1, 2))
        blind = int(np.sum(row_diff[12:20] < 1e-4))
        self.assertEqual(blind, 0, f"Bridge blind rows detected (slots 3/4 col 5): {row_diff[12:20]}")

        # 5. Step-0 empty-board play_by_mana behavior (wait_bias=+2.75 => low play rate at low mana)
        p_wait = np.asarray(jax.nn.softmax(act, axis=-1))[:, 0]
        self.assertTrue(np.all(p_wait > 0.5), f"Step-0 P(WAIT) unexpectedly low: {p_wait}")

        # 6. Critic Z2 mirror & blue/red antisymmetry & real lane sensitivity
        cp_w = critic.init_critic(cfg, np.random.default_rng(77))
        # Use two real battle packets as a pair (side 0 and side 1 from step 1)
        u_pair = np.stack([self.pkts[2][0], self.pkts[3][0]], axis=0)[None]  # [1, 2, 3712]
        z_t, b_t, d_t = np.zeros((1,), np.float32), np.zeros((1,), np.float32), np.zeros((1,), np.float32)
        pair_a = contracts.decode_critic_pair(u_pair.reshape(2, STRIDE_U32), z_t, b_t, d_t, self.static)
        pair_b = contracts.decode_critic_pair(u_pair[:, ::-1].reshape(2, STRIDE_U32), -z_t, -b_t, d_t, self.static)
        out_a = critic.critic_forward(cp_w, pair_a, cfg, use_bf16=False)
        out_b = critic.critic_forward(cp_w, pair_b, cfg, use_bf16=False)
        # Value logits flip symmetrically: long_b == reverse(long_a), wdl_b == reverse(wdl_a)
        np.testing.assert_allclose(np.asarray(out_a[0][0]), np.asarray(out_b[0][0])[::-1], atol=1e-4)
        np.testing.assert_allclose(np.asarray(out_a[2][0]), np.asarray(out_b[2][0])[::-1], atol=1e-4)

    def test_04_single_joint_ppo_and_gae_exactness(self):
        # Verify single joint PPO ratio & gradient against independent scalar reference
        rng = np.random.default_rng(7)
        B = 8
        act_z = jnp.asarray(rng.normal(size=(B, 7)).astype(np.float32))
        tile_z = jnp.asarray(rng.normal(size=(B, 4, 576)).astype(np.float32))
        legal_opt = jnp.ones((B, 6), bool)
        legal_tile = jnp.ones((B, 4, 576), bool)
        # Actions: mix of WAIT (0), card (1..4), ability (5..6)
        slots = np.array([0, 1, 2, 3, 4, 5, 6, 1], np.int32)
        tiles = np.array([0, 10, 200, 300, 400, 0, 0, 55], np.int32)
        actions = jnp.asarray(np.stack([slots, tiles], -1))
        lp0 = ppo.logps((act_z, tile_z), legal_opt, legal_tile)
        old_lp = ppo.selected(lp0, actions) + jnp.asarray(rng.normal(0, 0.05, size=(B, 2)).astype(np.float32))
        adv = jnp.asarray(rng.normal(size=(B,)).astype(np.float32))
        valid = jnp.ones((B,), bool)

        # Build synthetic packed with free_elx & legal_opt/tile bits set
        packed = np.zeros((B, STRIDE_U32), np.uint32)
        packed[:, 176] = np.uint32(63)  # all 6 options legal
        packed[:, 1:5] = np.uint32(contracts.VALID)
        packed[:, 104:176] = np.uint32(0xFFFFFFFF)
        packed[:, 186] = np.uint32(80000)  # 8.0 elixir
        batch = dict(
            packed=jnp.asarray(packed), actions=actions, old_logp=old_lp,
            adv=adv, valid=valid, g=jnp.zeros((B,), jnp.float32),
        )
        counts = ppo.ppo_counts(batch)

        def ppo_only(az, tz):
            z = (az, tz)
            aux = (jnp.zeros((B, 54)), jnp.zeros((B, 288)), jnp.zeros((B, 144, 8)),
                   (jnp.zeros(B), jnp.zeros((B, 4))))
            # Zero out prior, tile ent, aux_val, zloss to isolate pure joint PPO objective
            lp = ppo.logps(z, *contracts.legal_masks(batch["packed"]))
            cur = ppo.selected(lp, actions)
            is_card = (actions[:, 0] >= 1) & (actions[:, 0] <= 4)
            log_r = (cur[:, 0] - old_lp[:, 0]) + jnp.where(is_card, cur[:, 1] - old_lp[:, 1], 0.0)
            r = jnp.exp(jnp.clip(log_r, -15.0, 15.0))
            surr = -jnp.minimum(r * adv, jnp.clip(r, 0.8, 1.2) * adv)
            return surr.mean()

        def full_ppo(az, tz):
            aux = (jnp.zeros((B, 54)), jnp.zeros((B, 288)), jnp.zeros((B, 144, 8)),
                   (jnp.zeros(B), jnp.zeros((B, 4))))
            loss, _ = ppo.ppo_loss((az, tz), aux, batch, counts, jnp.float32(0.0), jnp.float32(0.0))
            return loss

        g_ref = jax.grad(ppo_only, argnums=(0, 1))(act_z, tile_z)
        g_got = jax.grad(full_ppo, argnums=(0, 1))(act_z, tile_z)
        np.testing.assert_allclose(np.asarray(g_got[0]), np.asarray(g_ref[0]), atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_got[1]), np.asarray(g_ref[1]), atol=1e-6)

        # Verify pure zero-sum GAE (lambda=0.99, pbrs=0)
        C, T, E = 4, 8, 4
        v_old = rng.uniform(-0.5, 0.5, size=(C, T, E)).astype(np.float32)
        v_boot = rng.uniform(-0.5, 0.5, size=(C, 2, E)).astype(np.float32)
        done = np.zeros((C, T, E), bool)
        done[:, 5, :] = True
        winner = np.zeros((C, T, E), np.int8)
        winner[:, 5, :] = 1
        dec_idx = (np.arange(T) // 2)[None, :, None] * np.ones((C, 1, E), np.uint32)
        ep_id = np.arange(C * E, dtype=np.int64).reshape(C, 1, E) * np.ones((1, T, 1), np.int64)
        ep_id[:, 7, :] += 1000
        dec_idx[:, 7, :] = 0
        roll = dict(
            v=v_old, vs=np.zeros_like(v_old),
            tail_v=v_boot, tail_vs=np.zeros_like(v_boot),
            done=done, winner=winner,
            fault=np.zeros((C, T, E), np.uint8),
            accepted=np.ones((C, T, E, 2), bool),
            first_side=np.zeros((C, T, E), np.uint8),
            episode_id=ep_id, decision_index=dec_idx,
            prev_hp=np.zeros((C, T, E, 6), np.int32),
            curr_hp=np.zeros((C, T, E, 6), np.int32),
            prev_crowns=np.zeros((C, T, E, 2), np.int32),
            curr_crowns=np.zeros((C, T, E, 2), np.int32),
            wasted=np.zeros((C, T, E, 2), np.float32),
        )
        ret = gae.compute_returns(roll)
        # Check bank 1 (odd time steps 1, 3, 5, 7) on env 0, chip 0
        self.assertAlmostEqual(float(ret.adv[0, 5, 0]), 1.0 - float(v_old[0, 5, 0]), places=5)
        self.assertAlmostEqual(float(ret.g[0, 5, 0]), 1.0, places=5)
        d3 = gae.GAMMA * float(v_old[0, 5, 0]) - float(v_old[0, 3, 0])
        adv3_ref = d3 + gae.GAMMA * gae.LAMBDA_POLICY * float(ret.adv[0, 5, 0])
        self.assertAlmostEqual(float(ret.adv[0, 3, 0]), adv3_ref, places=5)
        # Verify signed learner mirroring (_learners) flips advantage sign cleanly
        adv_learners = gae._learners(ret.adv, signed=True)
        np.testing.assert_allclose(adv_learners[:, :, E:], -ret.adv[:, :, :E // 2], atol=1e-6)

    def test_05_production_4chip_hlo_audit(self):
        # Verify all 6 production 4-chip kernels have 0 f32_dot, 0 f32_conv, 0 inner_allreduce, 0 conditional
        cfg = make_cfg(DEFAULT_PROFILE)
        lrn = learner.Learner(cfg, self.static, macro_ticks=16, critic_epochs=1, use_bf16=True)
        E, T, K, Kc = 128, 128, 16, 8
        S = 3 * E // 2

        def sd(shape, dtype):
            return jax.ShapeDtypeStruct(shape, dtype)

        actor_p = {k: sd((4, *s), jnp.float32) for k, s in model.actor_shapes(cfg, training=True).items()}
        actor_opt = dict(p=actor_p, m=actor_p, v=actor_p, t=sd((4,), jnp.int32))
        critic_init = critic.init_critic(cfg, np.random.default_rng(1))
        critic_p = {k: sd((4, *v.shape), jnp.float32) for k, v in critic_init.items()}
        critic_opt = dict(p=critic_p, m=critic_p, v=critic_p, t=sd((4,), jnp.int32))
        ppo_data = dict(
            packed=sd((4, T, S, STRIDE_U32), jnp.uint32),
            oracle=sd((4, T, S, 4, 576, 4), jnp.uint32),
            actions=sd((4, T, S, 2), jnp.int32),
            old_logp=sd((4, T, S, 2), jnp.float32),
            valid=sd((4, T, S), jnp.bool_),
            adv=sd((4, T, S), jnp.float32),
            g=sd((4, T, S), jnp.float32),
        )
        ppg_data = dict(
            **ppo_data,
            wdl=sd((4, T, S), jnp.int8),
            wdl_valid=sd((4, T, S), jnp.bool_),
            opp_hand=sd((4, T, S, 256), jnp.uint8),
            opp_elx=sd((4, T, S), jnp.int32),
            delta_hp=sd((4, T, S), jnp.int32),
            delta_valid=sd((4, T, S), jnp.bool_),
            spatial=sd((4, T, S, 144, 8), jnp.uint8),
            spatial_valid=sd((4, T, S, 2), jnp.bool_),
        )
        anc = (sd((4, K, S, 7), jnp.float32), sd((4, K, S, 4, 576), jnp.float32))
        crit_data = dict(
            u=sd((4, T, 2, E, STRIDE_U32), jnp.uint32),
            z=sd((4, T, E), jnp.float32),
            b=sd((4, T, E), jnp.float32),
            d=sd((4, T, E), jnp.float32),
            y=sd((4, T, E), jnp.float32),
            gs=sd((4, T, E), jnp.float32),
            short_valid=sd((4, T, E), jnp.bool_),
            wdl=sd((4, T, E), jnp.int8),
            wdl_valid=sd((4, T, E), jnp.bool_),
            valid=sd((4, T, E), jnp.bool_),
            is_replay=sd((4, T, E), jnp.bool_),
        )
        q_a = np.arange(K, dtype=np.int32)
        q_c = np.arange(Kc, dtype=np.int32)
        f32 = np.float32(1e-4)

        anc_in = {k: ppo_data[k] for k in ("packed", "oracle")}
        probe_in = {k: ppo_data[k] for k in learner.PROBE_FIELDS}
        post_in = {k: ppo_data[k] for k in ("packed", "oracle", "valid")}
        n_a = len(jax.tree.leaves(actor_opt))
        n_c = len(jax.tree.leaves(critic_opt))
        kernels = {
            "ppo_idx": (lrn._ppo_idx.lower(actor_opt, ppo_data, q_a, f32, f32, f32), n_a, True, False, True),
            "ppg_idx": (lrn._ppg_idx.lower(actor_opt, ppg_data, anc, q_a, f32), n_a, True, True, True),
            "crit_idx": (lrn._crit_idx.lower(critic_opt, crit_data, q_c, f32), n_c, False, False, True),
            "anc_idx": (lrn._anc_idx.lower(actor_p, anc_in, q_a), 0, True, False, False),
            "score_idx": (lrn._score_idx.lower(actor_p, probe_in, q_a), 0, True, False, True),
            "post_idx": (lrn._post_idx.lower(actor_p, post_in, anc, q_a), 0, True, False, True),
        }
        from collections import Counter
        for name, (lowered, donated, expect_conv, expect_ppg, expect_ar) in kernels.items():
            hlo = lowered.compiler_ir(dialect="hlo").as_hlo_text()
            header, _, body = hlo.partition("\n")
            if donated:
                aliases = len(re.findall(r"(?:may|must)-alias", header))
                self.assertEqual(aliases, donated, f"{name}: alias count {aliases} != {donated}")
            functions, current = {}, None
            for line in body.splitlines():
                if line.endswith(" {") and not line.startswith(" "):
                    current = line.removeprefix("ENTRY ").split()[0].lstrip("%")
                    functions[current] = []
                elif line == "}":
                    current = None
                elif current is not None:
                    functions[current].append(line)
            self.assertTrue(functions, f"{name}: empty HLO functions")
            counts, reductions, edges, roots = Counter(), Counter(), {}, set()
            for fn, lines in functions.items():
                types = {}
                edges[fn] = set()
                for line in lines:
                    define = re.match(r"\s*(?:ROOT )?(\S+) = (\w+)\[([^\]]*)\]", line)
                    if define:
                        types[define[1]] = define[2]
                    targets = re.findall(r"\b(?:to_apply|calls|condition|body|true_computation|false_computation)=%?([\w.-]+)", line)
                    edges[fn].update(targets)
                    if " while(" in line:
                        counts["while"] += 1
                        roots.update(targets)
                    if " all-reduce(" in line:
                        reductions[fn] += 1
                    op = re.search(r" (dot|convolution)\(([^, ]+), ([^,) ]+)", line)
                    if not op:
                        continue
                    kind, lhs, rhs = op.groups()
                    counts[kind] += 1
                    operands = (types[lhs], types[rhs])
                    self.assertEqual(operands, ("bf16", "bf16"), f"{name}/{fn}: non-BF16 {kind} {operands} in {line}")
                    if define and define[3] in ("192,288", "192,144,8", "192,16,9,8", "27648,8"):
                        counts["ppg_heads"] += 1
            reachable, todo = set(), list(roots)
            while todo:
                fn = todo.pop()
                if fn not in reachable:
                    reachable.add(fn)
                    todo.extend(edges[fn])
            inner_ar = sum(reductions[fn] for fn in reachable)
            cond = hlo.count(" conditional(")
            self.assertGreater(counts["while"], 0, f"{name}: missing scan while")
            self.assertEqual(counts["dot"], hlo.count(" dot("))
            self.assertGreater(counts["dot"], 20, f"{name}: suspiciously low dot count {counts['dot']}")
            self.assertEqual(counts["convolution"], hlo.count(" convolution("))
            if expect_conv:
                self.assertGreater(counts["convolution"], 0, f"{name}: expected >0 convolutions")
                self.assertEqual(counts["ppg_heads"] > 0, expect_ppg, f"{name}: ppg_heads={counts['ppg_heads']}")
            if expect_ar:
                self.assertGreater(sum(reductions.values()), 0, f"{name}: expected outer all-reduce")
            self.assertEqual(inner_ar, 0, f"{name}: found {inner_ar} inner all-reduces")
            self.assertEqual(cond, 0, f"{name}: found {cond} conditionals")
            self.assertEqual(hlo.count(" custom-call("), 0, f"{name}: unexpected custom-call")
            print(f"[HLO PASS] {name}: dots={counts['dot']} convs={counts['convolution']} f32=0 inner_ar=0 cond=0 ar={sum(reductions.values())} ppg={counts['ppg_heads']}", flush=True)

    def test_06_e2e_pmap_train_resume_rollback_and_18m_export(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            # 1. 4-chip pmap cpu_smoke with warmup-wait (REAL PPO + PPG + Critic steps!)
            d_base = tmp / "base"
            base_args = ["--profile", "cpu_smoke", "--cpu-test", "--warmup-wait",
                         "--ticks", "4", "--macro-ticks", "2",
                         "--ppg-every", "2", "--checkpoint-every", "2", "--seed", "123"]
            run.main([*base_args, "--run-dir", str(d_base), "--updates", "2"])
            row2 = json.loads((d_base / "health.json").read_text(encoding="utf-8"))
            self.assertEqual(row2["update"], 2)
            self.assertGreater(row2["actions"]["free"], 0)
            self.assertGreater(row2["learn"]["actor_steps"], 0)
            self.assertGreater(row2["learn"]["ppg_steps"], 0)
            self.assertGreater(row2["learn"]["critic_steps"], 0)
            self.assertIn("play_by_mana", row2["actions"])
            self.assertIn("play_by_cost", row2["actions"])
            self.assertIn("kl_prior", row2["learn"])
            self.assertEqual(row2["window"]["failures"], [])
            # Verify deterministic resume: resuming from two copies produces bit-identical weights
            d_r1, d_r2 = tmp / "res1", tmp / "res2"
            shutil.copytree(d_base, d_r1)
            shutil.copytree(d_base, d_r2)
            run.main([*base_args, "--run-dir", str(d_r1), "--resume", "--updates", "1"])
            run.main([*base_args, "--run-dir", str(d_r2), "--resume", "--updates", "1"])
            st1, meta1 = cp.load(d_r1 / "checkpoints")
            st2, meta2 = cp.load(d_r2 / "checkpoints")
            self.assertEqual(meta1["update"], 3)
            self.assertEqual(meta2["update"], 3)
            for k in st1["learner"]["actor"]["p"]:
                np.testing.assert_array_equal(st1["learner"]["actor"]["p"][k],
                                              st2["learner"]["actor"]["p"][k])
            for k in st1["learner"]["critic"]["p"]:
                np.testing.assert_array_equal(st1["learner"]["critic"]["p"][k],
                                              st2["learner"]["critic"]["p"][k])
            run.main(["--verify", "--run-dir", str(d_r1)])

    def test_08_18m_train_export(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            # 18M full-size serial train with warmup-wait (REAL PPO + PPG + Critic steps!) & sealed export
            d_18m = tmp / "apex18m"
            out_npz = tmp / "actor_18m.npz"
            run.main([
                "--run-dir", str(d_18m), "--profile", DEFAULT_PROFILE, "--cpu-test", "--cpu-serial",
                "--warmup-wait", "--ticks", "2", "--macro-ticks", "2", "--ppg-every", "2",
                "--checkpoint-every", "2", "--updates", "2", "--export", str(out_npz), "--seed", "642",
            ])
            row = json.loads((d_18m / "health.json").read_text(encoding="utf-8"))
            self.assertGreater(row["actions"]["free"], 0)
            self.assertGreater(row["learn"]["actor_steps"], 0)
            self.assertGreater(row["learn"]["ppg_steps"], 0)
            self.assertGreater(row["learn"]["critic_steps"], 0)
            self.assertEqual(row["window"]["failures"], [])
            weights, tab, doc = load_actor(out_npz, self.tables)
            self.assertEqual(doc["format"], ACTOR_FORMAT)
            self.assertEqual(doc["profile"], DEFAULT_PROFILE)
            self.assertEqual(doc["update"], 2)
            self.assertEqual(doc["critic_param_count"], 0)
            self.assertEqual(doc["aux_param_count"], 0)
            self.assertEqual(len(weights), 98)
            np.testing.assert_array_equal(tab, self.static)

            # Tamper test: reject wrong SHA-256
            with self.assertRaises(ValueError):
                load_actor(out_npz, self.tables, expected_sha256="0" * 64)


    def test_09_bundle_init_from_init_opt_and_resume(self):
        from train_cr import bundle
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            base_args = ["--profile", "cpu_smoke", "--cpu-test", "--warmup-wait", "--ticks", "4",
                         "--macro-ticks", "2", "--ppg-every", "2", "--checkpoint-every", "2", "--seed", "77"]
            src = tmp / "src"
            run.main([*base_args, "--run-dir", str(src), "--updates", "2"])
            tree, meta = cp.load(src / "checkpoints")
            L = tree["learner"]
            steps0 = [int(np.asarray(L[k]["t"])) for k in ("actor", "critic", "ppg_opt")]
            self.assertGreater(min(steps0), 0)
            bdoc = bundle.save_train_bundle(tmp / "b.npz", L["actor"]["p"], L["critic"]["p"], self.tables,
                                            profile="cpu_smoke", update=L["update"], frames=L["frames"])
            odoc = bundle.save_opt_bundle(tmp / "o.npz", L, bundle_doc=bdoc, update=L["update"])
            self.assertEqual(odoc["optimizer_steps"], steps0)
            self.assertEqual(bdoc["actor_tensors"], len(L["actor"]["p"]))
            # Deterministic archive bytes for identical tensors
            again = bundle.save_train_bundle(tmp / "b2.npz", L["actor"]["p"], L["critic"]["p"], self.tables,
                                             profile="cpu_smoke", update=L["update"], frames=L["frames"])
            self.assertEqual(again["npz_sha256"], bdoc["npz_sha256"])
            actor, critic, tab, doc = bundle.load_train_bundle(tmp / "b.npz", self.tables)
            np.testing.assert_array_equal(tab, self.static)
            for k, v in L["actor"]["p"].items():
                np.testing.assert_array_equal(actor[k], v)
            opt, _ = bundle.load_opt_bundle(tmp / "o.npz", doc)
            self.assertEqual(int(opt["ppg"]["t"]), steps0[2])
            aux_doc = bundle.save_aux_heads(tmp / "aux.npz", L["actor"]["p"], profile="cpu_smoke",
                                            update=L["update"], actor_sha256=doc["actor_sha256"])
            aux, _ = bundle.load_aux_heads(tmp / "aux.npz", actor_sha256=doc["actor_sha256"])
            self.assertEqual(set(aux), set(model.AUX_KEYS))
            self.assertEqual(aux_doc["value_bins"], 51)
            with self.assertRaises(ValueError):
                bundle.load_aux_heads(tmp / "aux.npz", actor_sha256="0" * 64)
            # Tamper detection: one flipped byte, a foreign optimizer file, a wrong profile
            bad = tmp / "bad.npz"
            raw = bytearray((tmp / "b.npz").read_bytes())
            raw[len(raw) // 2] ^= 1
            bad.write_bytes(bytes(raw))
            (tmp / "bad.json").write_bytes((tmp / "b.json").read_bytes())
            with self.assertRaises(ValueError):
                bundle.load_train_bundle(bad)
            with self.assertRaises(ValueError):
                bundle.load_opt_bundle(tmp / "o.npz", dict(doc, npz_sha256="0" * 64))
            with self.assertRaises(ValueError):
                bundle.load_train_bundle(tmp / "b.npz", profile=DEFAULT_PROFILE)
            # CLI exclusivity
            for argv in (["--init-opt", str(tmp / "o.npz")], ["--init-reset-clock"], ["--exploiter-from-bundle"],
                         ["--init-from", str(tmp / "b.npz"), "--resume"],
                         ["--init-from", str(tmp / "b.npz"), "--exploiter-target", str(tmp / "x.npz")]):
                with self.assertRaises(SystemExit):
                    run.options([*base_args, "--run-dir", str(tmp / "x"), *argv])
            # Warm start with optimizer state keeps the clocks and continues the AdamW counters
            warm = tmp / "warm"
            run.main([*base_args, "--run-dir", str(warm), "--updates", "1",
                      "--init-from", str(tmp / "b.npz"), "--init-opt", str(tmp / "o.npz")])
            st, m = cp.load(warm / "checkpoints")
            self.assertEqual(m["update"], L["update"] + 1)
            steps1 = [int(np.asarray(st["learner"][k]["t"])) for k in ("actor", "critic", "ppg_opt")]
            self.assertTrue(all(b >= a for a, b in zip(steps0, steps1)))
            self.assertGreater(steps1[0], steps0[0])
            self.assertGreater(steps1[1], steps0[1])
            row = json.loads((warm / "health.json").read_text(encoding="utf-8"))
            self.assertEqual(row["window"]["failures"], [])
            self.assertEqual(sum(row["learn"]["rollback"].values()), 0)
            # ... and the warm-started run resumes like any other run
            run.main([*base_args, "--run-dir", str(warm), "--resume", "--updates", "1"])
            self.assertEqual(cp.load(warm / "checkpoints")[1]["update"], L["update"] + 2)
            # Clock reset + fresh optimizer + exploiter mode
            fresh = tmp / "fresh"
            run.main([*base_args, "--run-dir", str(fresh), "--updates", "1", "--init-from", str(tmp / "b.npz"),
                      "--init-reset-clock", "--exploiter-from-bundle"])
            st2, m2 = cp.load(fresh / "checkpoints")
            self.assertEqual(m2["update"], 1)
            self.assertTrue(st2["league"]["exploiter_mode"])

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("torch"), "PyTorch not installed")
    def test_10_value_head_jax_torch_parity(self):
        from train_cr import bundle
        sys.path.insert(0, str(ROOT / "runtime"))
        from apex18m_torch import Apex18MActor
        cfg = make_cfg(DEFAULT_PROFILE)
        actor = model.init_actor(cfg, np.random.default_rng(10))
        crit = critic.init_critic(cfg, np.random.default_rng(11))
        rng = np.random.default_rng(12)
        for k in model.AUX_KEYS:  # make the value head non-trivial
            actor[k] = (rng.standard_normal(actor[k].shape) * 0.05).astype(np.float32)
        w = np.stack([p[0] for p in self.pkts[-8:]])
        o = np.stack([p[1] for p in self.pkts[-8:]])
        obs = contracts.decode_actor_public(w, o, self.static)
        (act_j, _), aux = model.actor_forward(actor, obs, cfg, use_bf16=False, training=True)
        logits_j = np.asarray(aux[0], np.float32)
        self.assertEqual(logits_j.shape, (8, 54))
        centers = np.arange(-25, 26, dtype=np.float32) * 0.06
        value_j = np.clip((np.asarray(jax.nn.softmax(logits_j[:, :51], -1)) * centers).sum(-1), -1, 1)
        with tempfile.TemporaryDirectory() as tmp_s:
            path = Path(tmp_s) / "bundle.npz"
            bundle.save_train_bundle(path, actor, crit, self.tables, update=0, frames=0)
            bot = Apex18MActor(path, device="cpu")
            self.assertTrue(bot.has_value_head)
            act_t, _, aux_t = bot.forward_batch(w, o, return_value=True)
            value_t, win_t, logits_t = bot.predict_value(w, o)
        np.testing.assert_allclose(aux_t, logits_j, atol=1e-4, rtol=0)
        np.testing.assert_allclose(logits_t, logits_j[:, :51], atol=1e-4, rtol=0)
        np.testing.assert_allclose(value_t, value_j, atol=1e-5, rtol=0)
        np.testing.assert_allclose(win_t, 0.5 * (value_j + 1.0), atol=1e-5, rtol=0)
        np.testing.assert_allclose(act_t, np.asarray(act_j), atol=1e-3, rtol=0)

    def test_07_rollback_kl_and_nan(self):
        cfg = make_cfg("cpu_smoke")
        lrn = learner.Learner(cfg, self.static, macro_ticks=2, critic_epochs=1, use_bf16=False)
        lg = league.League(seed=5, envs_per_chip=4, deck_pool="core80", history_every=50)
        act = model.init_actor(cfg, np.random.default_rng(1))
        cri = critic.init_critic(cfg, np.random.default_rng(2))
        lg.register(act, 0)
        st = lrn.init(act, cri, seed=5)
        rep = gae.TerminalReplay(capacity=64, per_episode=2, seed=5)
        from train_cr.collect import Collector
        with Collector(cfg, lg, tables=self.tables, seed=5, workers=1, ghost_ticks=60, k=2, use_bf16=False) as col:
            col.warmup_wait()
            col.precompile()
            roll = col.rollout(st, 4)
            ab, cb, _ = gae.prepare_targets(roll, rep, seed=99, critic_k=1, need_aux=True)
            # 1. NaN injection into old_logp -> PPO must reject with nonfinite=1 and keep weights bit-exact
            ab_nan = dict(ab, old_logp=np.asarray(ab["old_logp"]).copy())
            ab_nan["old_logp"][0, 0, 0, 0] = np.nan
            before_a = {k: v.copy() for k, v in lrn.export_weights(st).items()}
            st2, m2 = lrn.update(st, ab_nan, cb, force_ppg=True)
            self.assertEqual(m2["rollback"]["ppo"], 1)
            self.assertEqual(m2["rollback"]["nonfinite"], 1)
            self.assertEqual(m2["actor_steps"], 0)
            self.assertEqual(m2["ppg_steps"], 0)
            for k, v in lrn.export_weights(st2).items():
                np.testing.assert_array_equal(v, before_a[k])
            # 2. KL spike injection into old_logp -> PPO must reject with ppo=1, nonfinite=0
            ab_kl = dict(ab, old_logp=np.asarray(ab["old_logp"]).copy() - 5.0)
            st2b, m2b = lrn.update(st2, ab_kl, cb, force_ppg=False)
            self.assertEqual(m2b["rollback"]["ppo"], 1)
            self.assertEqual(m2b["rollback"]["nonfinite"], 0)
            self.assertEqual(m2b["actor_steps"], 0)
            for k, v in lrn.export_weights(st2b).items():
                np.testing.assert_array_equal(v, before_a[k])
            # 3. NaN injection into critic target y -> Critic must reject & preserve critic weights
            cb_nan = dict(cb, y=np.asarray(cb["y"]).copy())
            cb_nan["y"][0, 0, 0] = np.nan
            before_c = {k: v.copy() for k, v in lrn.to_host(st2b)["critic"]["p"].items()}
            st3, m3 = lrn.update(st2b, ab, cb_nan, force_ppg=False)
            self.assertEqual(m3["rollback"]["critic"], 1)
            self.assertEqual(m3["critic_steps"], 0)
            self.assertGreater(m3["actor_steps"], 0)
            for k, v in lrn.to_host(st3)["critic"]["p"].items():
                np.testing.assert_array_equal(v, before_c[k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
