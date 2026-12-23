"""Check the tour against the published snapshot without fitting or scoring models."""
import json
import unittest

from build import ROOT, tour_data


class TourTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def report(name):
            return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))
        raw = b"".join((ROOT / "snapshot" / f"part{i}.bin").read_bytes() for i in range(5))
        cls.data = tour_data(raw, report("validation.json"), report("holdout.json"))

    def test_example_matches_story(self):
        cases = self.data["cases"]
        self.assertEqual(cases["lightgbm"]["rank"], 1)
        self.assertEqual(cases["logistic"]["rank"], 24)
        self.assertEqual(cases["lightgbm"]["terms"][0][0], "housing_status")
        for model in cases.values():
            self.assertLessEqual(model["rank"], self.data["validation"][0]["k"])
            self.assertTrue(all(0 < amount <= 2 for _, amount in model["terms"]))

    def test_stages_and_audit_scale(self):
        one, two = self.data["validation"]
        self.assertEqual([one["k"], two["k"]], [1081, 2163])
        for model in self.data["test"].values():
            self.assertEqual(model["k"], 968)
            self.assertEqual(len(model["groups"]), 4)
            self.assertTrue(all(g["fpr"][2] <= .05 for g in model["groups"]))
