"""The calibration policy can be checked without a GPU or model weights."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.tune_search import assess, main, recommend


def sample(cap=8):
    def row(count, reason):
        return dict(ms=130., total_ms=150., evaluations=count, reason=reason)
    decisions = ([row(0, "gate") for _ in range(150)] +
                 [row(0, "forced") for _ in range(50)] +
                 [row(cap, "search") for _ in range(9)] +
                 [row(0, "value_timeout"), row(2, "budget"), row(4, "reply_timeout")])
    return dict(config=dict(evals=cap, budget_from_read=True), decisions=decisions,
                summary=dict(calls=len(decisions)))


class TuneTests(unittest.TestCase):
    def test_counts_unfinished_searches(self):
        run = sample()
        x = assess(run)
        self.assertEqual((x["searches"], x["full"], x["fill"], x["rejected"]), (12, 9, .75, []))
        self.assertIn("partial_searches", assess(run, min_fill=.8)["rejected"])
        self.assertIn("too_few_searches", assess(run, min_searches=13)["rejected"])

    def test_peak_and_root_timeout(self):
        slow = sample(32)
        slow["decisions"][0]["total_ms"] = 230.
        blocked = sample(16)
        blocked["decisions"][-1]["reason"] = "actor_timeout"
        failed = [assess(slow), assess(blocked)]
        self.assertEqual(failed[0]["rejected"], ["peak"])
        self.assertIn("root_fallback", failed[1]["rejected"])
        self.assertIsNone(recommend(failed))
        self.assertEqual(recommend([*failed, assess(sample(8)), assess(sample(4))]), 8)
        slow["decisions"][0]["total_ms"] = 250.
        self.assertEqual(assess(slow, safety_ms=0)["overruns"], 1)
        self.assertIsNone(recommend([assess(slow, safety_ms=0)]))

    def test_rejects_invalid_measurements(self):
        run = sample()
        for key, value in (("total_ms", float("nan")), ("evaluations", 9), ("ms", 175)):
            bad = deepcopy(run)
            bad["decisions"][0][key] = value
            with self.assertRaises(ValueError):
                assess(bad)
        run["config"]["budget_from_read"] = False
        with self.assertRaises(ValueError):
            assess(run)

    def test_isolated_profile_and_fallback(self):
        def bench(cmd, **kwargs):
            self.assertIn("--isolated", cmd)
            self.assertEqual(cmd[cmd.index("--steps")+1], "1440")
            n = int(cmd[cmd.index("--evals")+1])
            run = sample(n)
            run["config"]["isolated"] = True
            if n == 16:
                run["decisions"][-1]["reason"] = "host_timeout"
            Path(cmd[cmd.index("--out")+1]).write_text(json.dumps(run))
            return Mock(returncode=0)

        with TemporaryDirectory() as temp, patch("scripts.tune_search.subprocess.run", side_effect=bench):
            dest = Path(temp) / "trial"
            argv = ["tune", "--out", str(dest), "--isolated", "--caps", "8", "16",
                    "--sim-workers", "2", "--threads", "3", "--fast-bf16"]
            with patch.object(sys, "argv", argv+["--parallel", "2"]), self.assertRaises(ValueError):
                main()
            self.assertFalse(dest.exists())
            with patch.object(sys, "argv", argv), patch("builtins.print"), self.assertRaises(SystemExit) as cm:
                main()
            self.assertEqual(cm.exception.code, 0)
            profile = json.loads((dest / "summary.json").read_text())
            self.assertEqual(profile["recommended_evals"], 8)
            self.assertIn("root_fallback", profile["trials"][1]["rejected"])
            self.assertEqual(profile["isolated_seat"], dict(device="cpu", sim_workers=2, graph=True,
                                                            fast_bf16=True, threads=3))
            self.assertNotIn("engine", profile)


if __name__ == "__main__":
    unittest.main()
