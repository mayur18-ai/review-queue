"""Run these checks against saved results only, without touching the holdout."""
import hashlib
import json
from pathlib import Path
import unittest

BASE = Path(__file__).resolve().parent / "results"


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((BASE/"holdout.json").read_text(encoding="utf8"))
        cls.lock = json.loads((BASE/"policy.json").read_text())

    def test_frozen_policy(self):
        self.assertEqual(self.report["policy_sha256"], hashlib.sha256((BASE/"policy.json").read_bytes()).hexdigest())
        self.assertEqual(self.lock["validation_sha256"], hashlib.sha256((BASE/"validation.json").read_bytes()).hexdigest())
        self.assertEqual(self.report["primary"], self.lock["primary"])
        self.assertEqual(self.report["month"], 7)
        self.assertEqual(self.report["budget_bps"], 100)

    def test_counts(self):
        for m in self.report["models"].values():
            self.assertEqual(m["n"]//100, m["k"])
            for col in ("n","positives","negatives","k","tp","fn","fp","tn"):
                self.assertEqual(sum(g[col] for g in m["groups"]), m[col])
            for g in [m, *m["groups"]]:
                self.assertEqual(g["k"], g["tp"]+g["fp"])
                self.assertEqual(g["positives"], g["tp"]+g["fn"])
                self.assertEqual(g["negatives"], g["tn"]+g["fp"])
                self.assertEqual(g["n"], g["negatives"]+g["positives"])

    def test_suppression_and_intervals(self):
        for m in self.report["models"].values():
            for g in [m, *m["groups"]]:
                for key, count, denominator in (("fpr","fp","negatives"), ("recall","tp","positives")):
                    if g[denominator] < self.lock["min_"+denominator]:
                        self.assertIsNone(g[key])
                    else:
                        p, lo, hi = g[key]
                        self.assertAlmostEqual(p, g[count]/g[denominator])
                        self.assertTrue(0 <= lo <= p <= hi <= 1)

    def test_reported_difference(self):
        primary = self.report["models"][self.lock["primary"]]
        other = self.report["models"][self.lock["comparator"]]
        self.assertEqual(primary["tp"]-other["tp"], 23)
        self.assertEqual(other["fp"]-primary["fp"], 23)
