"""Host deadlines and cross-process state handoff."""
import time
import unittest
from unittest.mock import Mock

from runtime.crsim_v4_min import BAIT, HOG, CrSimV4Battle, CrSimV4Engine
from runtime.apex18m_decision import _public
from runtime.isolated_search import IsolatedSeat, _PendingTree
from runtime.kata_search import SearchConfig


class IsolationTests(unittest.TestCase):
    def test_late_play_is_discarded(self):
        real = Mock(ready=True)
        staged = _PendingTree(real)
        staged.commit(2, 17)
        real.commit.assert_not_called()
        staged.acknowledge((0, 0), (2, 17))
        real.commit.assert_not_called()
        with self.assertRaises(RuntimeError):
            staged.acknowledge((3, 15), (2, 17))
        staged.acknowledge((2, 17), (2, 17))
        real.commit.assert_called_once_with(2, 17)

    def test_deadline_order_and_reset(self):
        with CrSimV4Engine() as tables, CrSimV4Battle(tables) as game:
            game.init_paired_deck(8100, tables.deck_from_names(HOG), tables.deck_from_names(BAIT))
            with IsolatedSeat(SearchConfig(evals=4), device="cpu") as seat:
                w, e, fault = game.extract_obs_v4_public(0)
                self.assertFalse(fault)
                with self.assertRaises(ValueError):
                    seat.decide(w, e)
                seat.reset(side="blue", seed=8100)
                with self.assertRaises(ValueError):
                    seat.decide(w, e, evals=5)
                with self.assertRaises(ValueError):
                    seat.decide(w, e, started_ns=time.monotonic_ns() + 10**10)
                for _ in range(4):
                    w, e, fault = game.extract_obs_v4_public(0)
                    self.assertFalse(fault)
                    self.assertEqual(seat.decide(w, e, started_ns=time.monotonic_ns()-10**9), (0, 0))
                    self.assertEqual(seat.reason, "host_timeout")
                    self.assertEqual(seat.last_evals, 0)
                    game.step(5)
                w, e, fault = game.extract_obs_v4_public(0)
                self.assertEqual(seat.decide(w, e), (0, 0))
                self.assertEqual(seat.reason, "forced")
                with self.assertRaises(ValueError):
                    seat.decide(w, e)
                game.step(5)
                w, e, fault = game.extract_obs_v4_public(0)
                self.assertFalse(fault)
                legal, cells = _public(w, e)
                with self.assertRaises(ValueError):
                    seat.act(w, e, int(w[177])+1, (), legal, cells)
                self.assertIsNone(seat.act(w, e, int(w[177]), (), legal, cells))
                self.assertEqual(seat.last_depth, 0)
                self.assertEqual(seat.last_fast, 0)
                seat.reset(side=1, seed=7)
                self.assertEqual(seat.reason, "reset")
            seat.close()
            with self.assertRaises(RuntimeError):
                seat.reset(side=0, seed=0)


if __name__ == "__main__":
    unittest.main()
