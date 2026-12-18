"""Deterministic clocks let us test hardware scaling without sleeps."""
from __future__ import annotations

from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from runtime.adaptive_search import Pace, _Turn, search
from runtime.isolated_search import IsolatedSeat, _PendingTree
from runtime.kata_search import SearchConfig, SearchSeat
from scripts.kata_duel import parser, settings_for_run


class Scenario:
    """Independent row costs and a simulation clock for the search controller."""
    def __init__(self, rate=1., *, revealed=False, fail=0, terminal=False):
        self.now = 0.
        self.rate = rate
        self.actions = []
        self.calls = []
        self.enemy = []
        self.checkpoints = []
        self.all_revealed = revealed
        self.fail = fail
        self.terminal = terminal
        self.config = SearchConfig.adaptive()

    def request(self, w, e, seconds):
        n = len(w)
        self.calls.append((e is not None, n))
        cost = (.4 + .12*n)*self.rate*.001
        if seconds < cost or self.fail == len(self.calls):
            self.now += seconds
            return None
        self.now += cost
        if e is None:
            return np.zeros(n, np.float32)
        return np.zeros((n, 7)), np.zeros((n, 4, 576))

    def beam(self, ids, actions, *, start, enemy, with_policy, max_us):
        self.assert_ids(ids)
        if start:
            self.actions.extend(map(tuple, actions))
        self.enemy.append(enemy)
        n = len(ids)
        self.now += .00005*n*self.rate
        codes = np.zeros(n, np.int32)
        if start and self.terminal:
            codes[1] = 1
        # The policy sees no legal follow-up in the synthetic packet.
        fx = np.zeros((n, 1)) if with_policy or actions is None else None
        return np.zeros((n, 3712), np.uint32), codes, fx

    @staticmethod
    def assert_ids(ids):
        if len(ids) != len(set(ids)):
            raise AssertionError("A cached branch was reused concurrently")

    def play(self, ms=210, count=500, chunk=32):
        def curve(widths):
            return {k: (.4+.12*k)*self.rate for k in widths}
        pace = Pace(curve([n for n in (1, 2, 4, 8, 16) if n <= chunk]),
                    curve([n for n in (2, 4, 8, 16, 32) if n <= chunk]),
                    .05*self.rate, .05*self.rate)
        engine = SimpleNamespace(config=self.config, leaf_ms=1., chunk=chunk,
                                 tables=None, calibration=pace, network=self)
        seat = SearchSeat(engine)
        seat.reset(seed=1, side=0)
        seat.tree = self
        seat._progress = self.checkpoints.append
        moves = (((1, j, 35), -.0001*j) for j in range(count))
        with patch("runtime.adaptive_search.monotonic", lambda: self.now):
            move = search(seat, self.config, moves, (1, 0), ms*.001)
        return seat, move


class AdaptiveTests(unittest.TestCase):
    def test_default_duel_guards_the_serving_clock(self):
        def resolve(*flags):
            args = parser().parse_args(["--out", "sample", *flags])
            settings_for_run(args)
            return settings_for_run(args)
        auto = resolve("--adaptive")
        self.assertTrue(auto.timed and auto.isolated)
        self.assertEqual((auto.envs, auto.threads, auto.sim_workers), (1, 4, 2))
        self.assertFalse(resolve("--adaptive", "--shared").isolated)
        self.assertFalse(resolve("--adaptive", "--envs", "4").isolated)
        self.assertEqual(resolve("--adaptive", "--device", "cuda").threads, 1)
        fixed = resolve()
        self.assertFalse(fixed.timed or fixed.isolated)
        self.assertEqual((fixed.envs, fixed.threads, fixed.sim_workers), (32, 1, 1))
        with self.assertRaises(ValueError):
            resolve("--adaptive", "--isolated", "--envs", "2")

    def test_time_is_the_only_required_setting(self):
        cfg = SearchConfig.adaptive(210)
        self.assertIsNone(cfg.evals)
        self.assertTrue(cfg.deep and cfg.uses_tree)
        self.assertEqual(cfg.limited(64, None).evals, 64)
        self.assertIsNone(cfg.limited(None, 60).evals)
        for kw in (dict(time_ms=251), dict(time_ms=0), dict(q_filter=True),
                   dict(compact_replies=True), dict(margin=None)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SearchConfig.adaptive(**kw)
        for n, ms in ((129, None), (-1, None), (None, 211)):
            with self.assertRaises(ValueError):
                cfg.limited(n, ms)

    def test_widening_and_depth_track_time_and_hardware(self):
        results = []
        for rate in (1., 5., 30.):
            run = Scenario(rate)
            seat, move = run.play()
            self.assertLessEqual(run.now, .210001)
            self.assertEqual(seat.last_evals, sum(n for _, n in run.calls))
            self.assertEqual(seat.last_policy, sum(n for policy, n in run.calls if policy))
            self.assertEqual(seat.last_roots, len(set(run.actions)))
            self.assertEqual(len(run.actions), seat.last_roots)
            self.assertEqual(move, (1, 0))
            self.assertFalse(any(run.enemy))
            self.assertLessEqual(seat.last_depth, 3)
            results.append(seat.last_evals)
        self.assertGreater(results[0], 128)
        self.assertGreater(results[0], results[1])
        self.assertGreater(results[1], results[2])
        short, _ = Scenario().play(ms=25)
        self.assertLess(short.last_evals, results[0])

    def test_more_than_three_layers_only_after_all_reveals(self):
        run = Scenario(revealed=True)
        seat, move = run.play(count=64)
        self.assertEqual(seat.last_depth, 5)
        self.assertEqual(seat.last_evals, 64+4*2*16)
        self.assertEqual(seat.last_roots, 64)
        self.assertEqual(run.enemy, [False, True, True, False, True, True, False])
        self.assertEqual(seat.stop_reason, "exhausted")

    def test_slow_first_batch_returns_a_completed_prefix(self):
        run = Scenario(rate=90., fail=2)
        seat, move = run.play(ms=176, count=8, chunk=8)
        self.assertEqual(run.calls, [(False, 6)])
        self.assertEqual((seat.last_depth, seat.last_evals), (1, 6))
        self.assertEqual(seat.stop_reason, "time")
        self.assertEqual(move, run.checkpoints[-1])

    def test_first_stage_fallback_and_incomplete_rounds(self):
        for fail, expected, depth in [(1, 0, 0), (2, 32, 1), (3, 64, 1),
                                       (4, 80, 1), (5, 96, 2), (6, 112, 2)]:
            run = Scenario(fail=fail)
            seat, move = run.play()
            self.assertEqual((seat.last_evals, seat.last_depth), (expected, depth))
            self.assertEqual(move, run.checkpoints[-1])
            self.assertIn(seat.stop_reason, ("policy_timeout", "value_timeout"))
        seat, _ = Scenario().play(ms=.01)
        self.assertEqual(seat.last_evals, 0)

    def test_no_play_or_terminal_ends_early(self):
        none, _ = Scenario().play(count=0)
        self.assertEqual(none.last_evals, 0)
        test = Scenario(terminal=True)
        winner, move = test.play()
        self.assertEqual(move, (1, 1))
        self.assertEqual(winner.stop_reason, "win")
        self.assertEqual(winner.last_evals, 32)

    def test_partial_new_wave_keeps_the_previous_deep_comparison(self):
        run = Scenario(revealed=True)
        seat = SimpleNamespace(tree=run, pace=None, last_depth=0, _progress=run.checkpoints.append)
        turn = _Turn(seat, run.config, (1, 0), 1.)
        actions = np.array([[1, 3, 35], [2, 4, 35]])
        zero = np.zeros(2, np.int32)
        ids = np.arange(2)
        turn.compare(actions, zero, ids, np.array([.1, .2]), zero, 3)
        turn.compare(actions, zero, ids, np.array([.9, .2]), zero, 1)
        self.assertEqual(run.checkpoints, [(2, 4)])
        turn.compare(actions, zero, ids, np.array([.9, .2]), zero, 3)
        self.assertEqual(run.checkpoints[-1], (1, 3))
        turn.compare(actions, zero, ids, np.array([.9, .2]), np.array([0, 1]), 1)
        self.assertTrue(turn.won)
        self.assertEqual(run.checkpoints[-1], (2, 4))

    def test_next_packet_confirms_the_checkpoint_actually_played(self):
        host = IsolatedSeat.__new__(IsolatedSeat)
        host._serial = 3
        host._responses = Queue()
        host._responses.put((2, "move", "late"))
        for option in (1, 2):
            sample = ((option, 10), 8, "beam", 1, 0, 8, 1, 0, "")
            host._responses.put((3, "checkpoint", sample))
        # First receive a stale decision, then two completed checkpoints.
        with patch("runtime.isolated_search.time.monotonic_ns",
                   side_effect=[1, 1, 2, 3, 4, 101]):
            result = host._receive("move", 100)
        self.assertEqual(result[:3], ((2, 10), 8, "host_checkpoint"))
        tree = Mock()
        staged = _PendingTree(tree)
        staged.acknowledge(result[0], {(1, 10), (2, 10), (3, 10)})
        tree.commit.assert_called_once_with(2, 10)
        with self.assertRaises(RuntimeError):
            staged.acknowledge((3, 12), {(1, 10), (2, 10), (3, 10)})

    def test_recovery_from_queue_contention(self):
        pace = Pace({1: 1., 2: 1., 4: 2., 8: 3., 16: 5.},
                    {2: 1., 4: 2., 8: 3., 16: 5., 32: 10.}, .1, .1)
        fast = pace.wave_width(100)
        for _ in range(4):
            pace.observe_root(50.)
        self.assertLess(pace.wave_width(100), fast)
        for _ in range(35):
            pace.observe_root(1.)
        self.assertEqual(pace.wave_width(100), fast)


if __name__ == "__main__":
    unittest.main()
