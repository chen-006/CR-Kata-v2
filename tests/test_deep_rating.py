"""Synthetic unit tests for the local four-opponent fit, no agents are run."""
from __future__ import annotations

import unittest
import numpy as np

from scripts.deep_rating import EDGES, EXAMINERS, SCALE, fit, report
from scripts.deep_collect import check_auto


def balanced():
    return [dict(player=a, opponent=b, pair=0, slot=i, points=float(i), overrun=False, opening=f"{b}_{i}")
            for a, b in EDGES for i in (0, 1)]


class RatingTests(unittest.TestCase):
    def test_identical_results_give_ties(self):
        doc = report(balanced(), repeats=8)
        self.assertEqual(set(doc["rating"]), {"64", "128", "base", *EXAMINERS})
        self.assertEqual(set(doc["rating"].values()), {0.})
        self.assertEqual(doc["delta128_64"]["paired_95"], [0., 0.])

    def test_reject_unpaired_and_unexpected_games(self):
        rows = balanced()
        for changed in (rows[:-1], rows+[rows[0]], [dict(rows[0], opening="other")]+rows[1:],
                        [dict(rows[0], opponent="other")]+rows[1:]):
            with self.assertRaises(ValueError):
                report(changed, repeats=8)

    def test_overrun_cannot_help(self):
        rows = balanced()
        next(r for r in rows if r["opponent"] == "golem" and
             r["player"] == "64" and r["slot"] == 1)["overrun"] = True
        raw, strict = [report(rows, strict=s, repeats=8) for s in (False, True)]
        self.assertEqual(raw["rating"]["64"], 0.)
        self.assertLess(strict["rating"]["64"], strict["rating"]["128"])
        self.assertEqual(strict["matches"]["golem"]["64"]["overrun_games"], 1)

    def test_adaptive_uses_only_the_declared_pairings(self):
        rows = [dict(r, player="auto" if r["player"] == "64" else r["player"]) for r in balanced()]
        single = [r for r in rows if r["player"] != "128"]
        doc = report(single, repeats=8, bots=("auto",))
        self.assertEqual(set(doc["rating"]), {"auto", "base", *EXAMINERS})
        self.assertEqual(doc["rating"]["auto"], 0.)
        self.assertNotIn("delta128_64", doc)
        with self.assertRaises(ValueError):
            report(rows, repeats=8, bots=("auto",))
        pair = report(rows, repeats=8, bots=("128", "auto"))
        self.assertEqual(pair["deltaauto_128"]["estimate"], 0.)
        rows[0]["opening"] = "wrong"
        with self.assertRaises(ValueError):
            report(rows, repeats=8, bots=("128", "auto"))

    def test_rating_scale(self):
        true = {"base": 0., "64": 85., "128": 190., "r3": 20., "golem": -40., "ppo": 15.}
        p = np.array([1./(1.+np.exp((true[b]-true[a])/SCALE)) for a,b in EDGES])
        pred, cov = fit(1.e7*p[None, :], np.full(len(EDGES), 1.e7))
        np.testing.assert_allclose(pred[0, :2], [85., 190.], atol=.001)
        self.assertTrue((np.linalg.eigvalsh(cov)>0).all())

    def test_adaptive_telemetry_allows_widening_and_rejects_corrupt_logs(self):
        check_auto(208, 5, [80, 2, 64, "time"], "valid")
        for extra in ([80, 0, 64, "time"], [80, 2, 129, "time"], [80, 2], [0, 1, 0, 1]):
            with self.assertRaises(ValueError):
                check_auto(208, 5, extra, "broken")


if __name__ == "__main__":
    unittest.main()
