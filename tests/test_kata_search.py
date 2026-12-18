"""Run after fetching the weights and building the match and search libraries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from runtime import apex18m_decision as policy
from runtime.apex18m_torch import Apex18MActor, init_seat_rng
from runtime.crsim_v4_min import BAIT, HOG, CrSimV4Battle, CrSimV4Engine
from runtime.kata_search import Plan, SearchConfig, SearchEngine, SearchSeat, propose
from runtime.public_tree import PublicTables, PublicTree
from runtime.search_inference import Forward, NetworkQueue, baseline, load_value
from scripts.kata_duel import paired_stats


def fake_board():
    w = np.zeros(3712, np.uint32)
    w[0], w[23] = 65536 + 1792, 65536 + 1793
    w[176], w[178] = 0b010110, (60 << 8) | 16
    w[186] = 50000
    w[192:384] = 0xffffffff
    w[122], w[140] = 0b1011, 0b100
    e = np.zeros((4, 576, 4), np.uint32)
    act = np.array([-1, -10, 1, 1, 3, .5, 4], np.float32)
    tile = np.zeros((4, 576), np.float32)
    return w, e, act, tile


class PolicyTests(unittest.TestCase):
    def test_limits(self):
        for kw in (dict(evals=-1), dict(evals=1.5), dict(evals=True), dict(evals=4097),
                   dict(time_ms=251), dict(time_ms=0), dict(ticks=0), dict(ticks=300),
                   dict(wait=float("nan")), dict(replies=-1), dict(reply_weight=1.1),
                   dict(reply_ticks=-1), dict(self_followup="yes")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SearchConfig(**kw)

    def test_proposals(self):
        w, e, act, tile = fake_board()
        legal, cells = policy._public(w, e)
        for n in (0, 1, 2, 3, 8, 16, 4096):
            for wait in (-1, .1):
                cfg = SearchConfig(evals=n, wait=wait, replies=3)
                plan = propose(w, e, act, tile, legal, cells, (2, 3), cfg, revealed=True)
                if n < 2:
                    self.assertIsNone(plan)
                    continue
                self.assertEqual(tuple(plan.actions[0]), (2, 3, 35))
                self.assertLessEqual(len(plan.actions)+2*plan.replies, n)
                self.assertEqual(len(set(map(tuple, plan.actions))), len(plan.actions))
                for slot, pos, ticks in plan.actions:
                    self.assertTrue(not slot or legal[slot-1])
                    self.assertTrue(cells[slot-1, pos] if 1 <= slot <= 4 else pos == 0)
        self.assertIsNone(propose(w, e, act, tile, legal, cells, (0, 0), cfg))
        w[186] = 100000
        plan = propose(w, e, act, tile, legal, cells, (2, 3), cfg)
        self.assertFalse(np.any(plan.actions[:, 0] == 0))

    def test_priority_and_fallback(self):
        plan = Plan(np.array([[1, 5, 35], [2, 3, 35], [2, 6, 35]], np.int32),
                    np.array([0, -.01, -.1]), (1, 5), 2)
        v = np.array([.2, .5, -.8])
        for statuses, expect in (([0, 0, 1], (2, 6)), ([0, 2, 3], (1, 5)),
                                 ([0, 0, 0], (2, 3)), ([-1, 0, 1], (1, 5)),
                                 ([0, -1, 0], (1, 5)), ([2, 3, 2], (2, 3))):
            self.assertEqual(plan.select(v, np.array(statuses)), expect)
        self.assertEqual(plan.select(v[:1], np.array([0])), (1, 5))
        self.assertIsNone(plan.shortlist(v, np.array([0, 0, 1])))
        self.assertIsNone(plan.shortlist(v[:2], np.array([0, 0])))
        idx = plan.shortlist(v, np.zeros(3))
        self.assertEqual(idx.tolist(), [1, 0])
        self.assertEqual(plan.combine(idx, v, v[idx], np.array([0, 1]), SearchConfig()), (1, 5))

    def test_revealed_reply_budget(self):
        w, e, a, t = fake_board()
        legal, cells = policy._public(w, e)
        for known in (False, True):
            for own in (False, True):
                cfg = SearchConfig(evals=12, replies=6, self_followup=own)
                plan = propose(w, e, a, t, legal, cells, (2, 3), cfg, revealed=known)
                self.assertEqual(plan.replies, 3 if known or own else 0)
                self.assertEqual(plan.self_followup, own and not known)
                self.assertLessEqual(len(plan.actions)+plan.replies*2, cfg.evals)

    def test_paired_scores(self):
        template = dict(pair=2, seed=88, left=1, right=2, faults=0, refused=0)
        win = dict(template, seat=0, result=1)
        loss = dict(template, seat=1, result=-1)
        self.assertEqual(paired_stats([win, loss])["paired_score_ci95"], [.5, .5])
        with self.assertRaises(ValueError):
            paired_stats([win, loss, loss])
        with self.assertRaises(ValueError):
            paired_stats([win])
        with self.assertRaises(ValueError):
            paired_stats([win, dict(loss, seed=89)])

    def test_deadline_fallback(self):
        w, e, act, tile = fake_board()
        settings = policy.Settings(finish=0)
        engine = SimpleNamespace(leaf_ms=1., chunk=2, network=Mock(), config=SearchConfig(evals=2),
                                 tables=None, settings=settings)
        seat = SearchSeat(engine)
        seat.reset(seed=12, side="red")
        engine.network.request.return_value = None
        state = seat.state
        self.assertEqual(seat.decide(w, e), (0, 0))
        self.assertEqual(seat.state, policy._split(state)[0])
        self.assertEqual(seat.reason, "actor_timeout")
        with self.assertRaises(ValueError):
            seat.decide(w, e)
        seat.reset(seed=12, side=1)
        seat.tree = Mock()
        seat.tree.observe.return_value = True
        seat.tree.expand.return_value = (np.stack([w, w]), np.array([0, 0]))
        act[0], act[2] = -24, 20
        tile[1, 1] = 20
        engine.network.request.side_effect = [(act[None], tile[None]), None]
        self.assertEqual(seat.decide(w, e), (2, 1))
        self.assertEqual(seat.reason, "value_timeout")
        self.assertEqual(seat.last_evals, 0)
        seat.tree.commit.assert_called_once_with(2, 1)
        seat.close()
        with self.assertRaises(RuntimeError):
            seat.reset(seed=12, side=1)

    def test_temporary_limits(self):
        w, e, a, tile = fake_board()
        settings = policy.Settings(finish=0)
        engine = SimpleNamespace(leaf_ms=.1, chunk=4, network=Mock(), config=SearchConfig(evals=6),
                                 tables=None, settings=settings)
        seat = SearchSeat(engine)
        seat.reset(seed=19, side=1)
        seat.tree = Mock()
        seat.tree.all_revealed = False
        a[0], a[2] = -24, 20
        tile[1, 1] = 20
        def network(words, effects, remaining):
            return (a[None], tile[None]) if effects is not None else np.zeros(len(words))
        engine.network.request.side_effect = network
        def expand(actions, **kwargs):
            return np.stack([w]*len(actions)), np.zeros(len(actions), np.int32)
        seat.tree.expand.side_effect = expand
        for bad in ({"evals": 7}, {"time_ms": 230}, {"time_ms": 0}, {"evals": -1}):
            with self.assertRaises(ValueError):
                seat.decide(w, e, **bad)
        for i, cap in enumerate([0, 2, None]):
            w[177] = i * 5
            self.assertEqual(seat.decide(w, e, evals=cap, time_ms=180), (2, 1))
            self.assertEqual(seat.last_evals, 3 if cap is None else cap)
        self.assertEqual(seat.tree.observe.call_count, 3)
        self.assertEqual(seat.tree.commit.call_count, 3)

    def test_queue_ownership(self):
        started, resume = Event(), Event()

        def delayed(w, e):
            started.set()
            resume.wait(5)
            return w, e

        delayed.model = SimpleNamespace(device=torch.device("cpu"))
        queue = NetworkQueue(delayed, width=2)
        try:
            with ThreadPoolExecutor(1) as pool:
                x = np.arange(2).reshape(1, 2)
                pending = pool.submit(queue.request, x, x + 3, .05)
                self.assertTrue(started.wait(3))
                self.assertIsNone(queue.request(x, x, 0))
                self.assertIsNone(queue.request(x, x, .005))
                self.assertIsNone(pending.result(timeout=2))
                resume.set()
                a, b = queue.request(x, x + 2, 2)
                np.testing.assert_array_equal(a, x)
                np.testing.assert_array_equal(b, x+2)
        finally:
            resume.set()
            queue.close()
        queue.close()
        with self.assertRaises(RuntimeError):
            queue.request(x, x, 1)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.game_tables = CrSimV4Engine()
        cls.search_tables = PublicTables()

    @classmethod
    def tearDownClass(cls):
        cls.game_tables.close()
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tables = self.game_tables
        self.game = CrSimV4Battle(tables)
        self.addCleanup(self.game.close)
        self.game.init_paired_deck(8100, tables.deck_from_names(HOG), tables.deck_from_names(BAIT))

    def tree(self, side):
        tree = PublicTree(self.search_tables)
        self.addCleanup(tree.close)
        tree.reset(side)
        return tree

    def observe(self, side):
        w, e, fault = self.game.extract_obs_v4_public(side)
        self.assertEqual(fault, 0)
        return w, e

    def test_private_field_rejected(self):
        w, e = self.observe(0)
        t = self.tree(0)
        for index in (88, 103, 3200, 3711, 368):
            x = w.copy()
            x[index] ^= 1
            with self.assertRaises(ValueError):
                t.observe(x)
            with self.assertRaises(ValueError):
                policy._public(x, e)
        self.assertTrue(t.observe(w))
        self.assertFalse(t.all_revealed)
        with self.assertRaises(ValueError):
            t.expand([(0, 0, 35)], forecast=True)
        with self.assertRaises(ValueError):
            t.expand([(0, 0, 35)], responses=[(0, 0, 35)])
        t.close()
        t.close()
        with self.assertRaises(RuntimeError):
            t.reset(0)

    def test_public_branches_and_private_perturbation(self):
        # Compare two independent public trees. Only the test fixture sees the game.
        for side in (0, 1):
            with self.subTest(side=side), CrSimV4Battle(self.game_tables) as clone:
                self.game.init_paired_deck(8100, self.game_tables.deck_from_names(HOG),
                                           self.game_tables.deck_from_names(BAIT))
                t, u = self.tree(side), self.tree(side)
                for tick in range(0, 301, 5):
                    w, e = self.observe(side)
                    self.assertTrue(t.observe(w))
                    if tick == 300:
                        self.game.clone_active_to(clone)
                        clone.debug_perturb_private_state(1-side, 100000, 1234567, 0, 135)
                        self.assertNotEqual(clone.state_hash(), self.game.state_hash())
                        v, effects, fault = clone.extract_obs_v4_public(side)
                        self.assertEqual(fault, 0)
                        np.testing.assert_array_equal(v, w)
                        np.testing.assert_array_equal(effects, e)
                        self.assertTrue(u.observe(v))
                        break
                    self.assertTrue(u.observe(w))
                    self.game.step(5)
                legal, cells = policy._public(w, e)
                k = int(np.flatnonzero(legal[:4])[0])
                p = int(np.flatnonzero(cells[k])[0])
                before = t.snapshot()
                original = self.game.state_hash()
                rows = [[k+1, p, 35], [0, 0, 35]]
                leaves, status = t.expand(rows)
                self.assertEqual(status.tolist(), [0, 0])
                self.assertEqual(leaves[:, 177].tolist(), [335, 335])
                self.assertFalse(np.array_equal(leaves[0], leaves[1]))
                np.testing.assert_array_equal(t.snapshot(), before)
                np.testing.assert_array_equal(u.expand(rows)[0], leaves)
                self.assertEqual(self.game.state_hash(), original)
                self.assertTrue(t.commit(k+1, p))
                self.assertTrue(self.game.submit_action(side, k+1, p)[0])
                self.game.step(35)
                actual, _ = self.observe(side)
                np.testing.assert_array_equal(leaves[0, 179:187], actual[179:187])
                self.assertTrue(t.observe(actual))

    def test_parallel_replica(self):
        for n in (0, 9, False, 1.5):
            with self.assertRaises(ValueError):
                PublicTree(self.search_tables, workers=n)
        serial = self.tree(0)
        parallel = PublicTree(self.search_tables, workers=4)
        self.addCleanup(parallel.close)
        parallel.reset(0)
        for _ in range(61):
            w, e = self.observe(0)
            self.assertTrue(serial.observe(w))
            self.assertTrue(parallel.observe(w))
            self.game.step(5)
        legal, cells = policy._public(w, e)
        k = int(np.flatnonzero(legal[:4])[0])
        rows = [(k+1, int(p), 35) for p in np.flatnonzero(cells[k])[::19]]
        self.assertGreater(len(rows), 4)
        for mode in ({}, {"forecast": True, "self_followup": True},
                     {"responses": [[0, 0, 35]]*len(rows), "self_followup": True}):
            expected = serial.expand(rows, **mode)
            got = parallel.expand(rows, **mode)
            limited = parallel.expand(rows, max_us=500, **mode)
            self.assertEqual(len(got), len(expected))
            self.assertTrue(np.all(got[1] >= 0))
            for a, b, c in zip(got, expected, limited):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(c, b[:len(c)])
        np.testing.assert_array_equal(serial.snapshot(), parallel.snapshot())

    def test_leaf_logits_exact(self):
        self.game.step(300)
        packets = [self.observe(s) for s in (0, 1)]
        words, effects = (np.stack(x) for x in zip(*packets))
        model = load_value("cpu")
        with torch.inference_mode():
            expected = model.forward_batch(words, effects, return_value=True)[2]
            actual = model.forward_tensors(torch.from_numpy(words.view(np.int32)), None)
            np.testing.assert_array_equal(actual.numpy(), expected)
            np.testing.assert_array_equal(Forward(model, value=True)(words),
                                          model.predict_value(words, effects)[0])

    def test_continuation_before_reveal(self):
        tree = self.tree(1)
        for _ in range(61):
            w, _ = self.observe(1)
            self.assertTrue(tree.observe(w))
            self.game.step(5)
        self.assertFalse(tree.all_revealed)
        original = tree.snapshot()
        moves = [[0, 0, 35]]
        view, code, oracle = tree.expand(moves, forecast=True, self_followup=True)
        self.assertEqual(code.tolist(), [0])
        np.testing.assert_array_equal(view, tree.expand(moves)[0])
        legal, cells = policy._public(view[0], oracle[0])
        slot = int(np.flatnonzero(legal[:4])[0])
        tile = int(np.flatnonzero(cells[slot])[0])
        future, status = tree.expand(moves, responses=[[slot+1, tile, 40]], self_followup=True)
        self.assertEqual(status.tolist(), [0])
        self.assertEqual(int(future[0, 177]), int(original[177])+75)
        np.testing.assert_array_equal(original, tree.snapshot())

    def test_cached_beam_matches_independent_simulation(self):
        tree = PublicTree(self.search_tables, 2)
        self.addCleanup(tree.close)
        tree.reset(0)
        for step in range(61):
            w, e = self.observe(0)
            self.assertTrue(tree.observe(w))
            if step < 60:
                self.game.step(5)
        legal, cells = policy._public(w, e)
        k = np.flatnonzero(legal[:4])[0]
        tiles = np.flatnonzero(cells[k])[:4]
        moves = np.array([(k+1, pos, 35) for pos in tiles], dtype=np.int32)
        ids = np.arange(len(moves))
        old = tree.snapshot()
        first, status, _ = tree.beam(ids, moves, start=True)
        expected, codes = tree.expand(moves)
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(status, codes)
        with self.assertRaises(ValueError):
            tree.beam([0, 0])
        with self.assertRaises(ValueError):
            tree.beam([0], enemy=True)
        keep = ids[::-2]
        forecasts, _, o = tree.beam(keep)
        ref, _, oracle = tree.expand(moves[keep], forecast=True, self_followup=True)
        np.testing.assert_array_equal(forecasts, ref)
        np.testing.assert_array_equal(o, oracle)
        wait = [(0, 0, 25)] * len(keep)
        second, _, o2 = tree.beam(keep, wait, with_policy=True)
        np.testing.assert_array_equal(second, tree.expand(
            moves[keep], responses=wait, self_followup=True)[0])
        np.testing.assert_array_equal(o2, tree.beam(keep)[2])
        third, _, _ = tree.beam(keep, wait)
        longer = moves[keep].copy()
        longer[:, 2] += 50
        np.testing.assert_array_equal(third, tree.expand(longer)[0])
        np.testing.assert_array_equal(tree.snapshot(), old)
        self.game.step(5)
        self.assertTrue(tree.observe(self.observe(0)[0]))
        with self.assertRaises(ValueError):
            tree.beam([0])

    def test_three_layer_accounting(self):
        from runtime.action_value import ActionValue, ReplyRanker
        from time import monotonic
        import dataclasses
        tree = self.tree(0)
        for idx in range(61):
            words, oracle = self.observe(0)
            self.assertTrue(tree.observe(words))
            if idx < 60:
                self.game.step(5)
        legal, cells = policy._public(words, oracle)
        k = int(np.flatnonzero(legal[:4])[0])
        fallback = (k+1, int(np.flatnonzero(cells[k])[0]))
        tile = np.zeros((4, 576), np.float32)
        act = np.zeros(7, np.float32)
        classes = []
        def infer(w, e, seconds):
            classes.append((len(w), e is not None))
            if e is None:
                return np.zeros(len(w), np.float32)
            return np.tile(act, (len(w), 1)), np.tile(tile, (len(w), 1, 1))
        engine = SimpleNamespace(tables=None, leaf_ms=1., chunk=32,
                                 network=SimpleNamespace(request=infer),
                                 action_value=ActionValue(), reply_ranker=ReplyRanker())
        seat = SearchSeat(engine)
        seat.tree = tree
        for cap in (64, 128):
            for quick in (False, True):
                classes.clear()
                seat.last_fast = seat.last_evals = seat.last_depth = 0
                cfg = SearchConfig(evals=cap, deep=True, q_filter=quick, compact_replies=quick)
                roots, breadth = ((6, 5) if cap == 64 else (8, 9)) if quick else (cap//2, 0)
                count = cap-roots-4*(1+breadth) if quick else roots
                plan = propose(words, oracle, act, tile, legal, cells, fallback,
                               dataclasses.replace(cfg, evals=count, replies=0))
                if quick:
                    plan = seat._filter(plan, words, oracle, roots)
                move = seat._deep_search(plan, cfg, monotonic()+10., breadth=breadth)
                self.assertTrue(legal[move[0]-1] and cells[move[0]-1, move[1]])
                self.assertEqual(seat.last_depth, 3)
                self.assertEqual(sum(n for n, _ in classes)+seat.last_fast, seat.last_evals)
                self.assertLessEqual(seat.last_evals, cap)
                if quick:
                    self.assertEqual(classes, [(roots, False), (4, False)])
                    self.assertGreaterEqual(seat.last_fast, count)
                else:
                    self.assertEqual(seat.last_evals, cap)
                    self.assertEqual(sum(n for n, actor in classes if actor), cap//4)

    def test_public_reveals_enable_replies(self):
        tree = self.tree(0)
        played = set()
        last = -100
        for tick in range(0, 3000, 5):
            w, _ = self.observe(0)
            self.assertTrue(tree.observe(w))
            if tree.all_revealed:
                break
            if tick - last >= 50 and len(played) < 8:
                # The test harness controls the other seat. The public tree
                # never receives its chosen orders or hidden hand.
                opp, effects = self.observe(1)
                legal, cells = policy._public(opp, effects)
                for k in np.flatnonzero(legal[:4]):
                    card = int(opp[1+k]) & 65535
                    if card not in played:
                        pos = int(np.flatnonzero(cells[k])[0])
                        self.assertTrue(self.game.submit_action(1, int(k)+1, pos)[0])
                        played.add(card)
                        last = tick
                        break
            self.game.step(5)
        self.assertEqual(len(played), 8)
        self.assertTrue(tree.all_revealed)
        self.assertGreater(tick, last)
        self.assertEqual(tree.stats[2], 0)
        before = tree.snapshot()
        moves = [[0, 0, 35], [0, 0, 40]]
        views, code, oracle = tree.expand(moves, forecast=True)
        self.assertEqual(code.tolist(), [0, 0])
        for row, effect in zip(views, oracle):
            policy._public(row, effect)
            hand = set(int(i) & 65535 for i in row[1:6]) - {0}
            self.assertTrue(hand and hand <= played)
        response = [[0, 0, 25], [0, 0, 20]]
        leaves, code = tree.expand(moves, responses=response)
        self.assertEqual(code.tolist(), [0, 0])
        self.assertEqual(leaves[:, 177].tolist(), [tick+60, tick+60])
        tree.beam([0, 1], moves, start=True)
        world, _, fx = tree.beam([0, 1], enemy=True)
        np.testing.assert_array_equal(world, views)
        np.testing.assert_array_equal(fx, oracle)
        branches, _, _ = tree.beam([0, 1], response, enemy=True)
        np.testing.assert_array_equal(branches, leaves)
        np.testing.assert_array_equal(tree.snapshot(), before)
        tree.reset(1)
        self.assertFalse(tree.all_revealed)
        self.assertFalse(tree.observe(self.observe(1)[0]))  # No history at a mid-game reset

    def test_budget_zero_matches_release(self):
        actor, cfg = baseline()
        model = Apex18MActor(actor, device="cpu")
        with SearchEngine(SearchConfig(evals=0), device="cpu") as runtime:
            seats = [runtime.new_seat(side=s, seed=8100) for s in (0, 1)]
            state = [init_seat_rng(8100, s) for s in (0, 1)]
            self.assertIsNone(runtime.tables)
            for i in range(3):
                for s, seat in enumerate(seats):
                    w, e = self.observe(s)
                    a, p, state[s] = policy.sample_action(model, w, e, state[s], cfg)
                    self.assertEqual(seat.decide(w, e), (a, p))
                    self.assertEqual(seat.state, state[s])
                    self.assertEqual(seat.last_evals, 0)
                self.game.step(150)


if __name__ == "__main__":
    unittest.main()
