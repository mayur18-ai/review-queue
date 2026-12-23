"""Independent checks of the case explorer's exported browser arrays."""
import base64
import gzip
import json
import unittest
import numpy as np
from scipy.special import expit

from explain import OUT, RESULTS, NUM, CAT, development, features, sha


def unpack(text, dtype):
    return np.frombuffer(gzip.decompress(base64.b64decode(text)), dtype=dtype)


@unittest.skipUnless((OUT / "explanations.json").exists(), "Run explain.py to test the export")
class ExplanationExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = OUT / "explanations.json"
        cls.data = json.loads(cls.path.read_text())
        cls.stats = json.loads((RESULTS / "explanations.json").read_text())
        cls.report = json.loads((RESULTS / "validation.json").read_text())
        cls.ids = unpack(cls.data["ids"], "<u4")
        cls.labels = unpack(cls.data["labels"], "u1")

    def test_provenance(self):
        self.assertEqual(sha(self.path), self.stats["payload_sha256"])
        self.assertEqual(sha(OUT / "validation.npz"), self.stats["scores_sha256"])
        self.assertEqual(self.report["scores_sha256"], self.stats["scores_sha256"])
        self.assertEqual(self.report["features"], NUM + CAT)
        self.assertEqual(self.report["validation_month"], 6)

    def test_display_values(self):
        df, _ = development()
        cohort = df[df.month == 6]
        np.testing.assert_array_equal(self.ids, cohort.case_id)
        np.testing.assert_array_equal(self.labels, cohort.fraud_bool)
        expected = features(cohort)
        values = unpack(self.data["values"], "<f4").reshape(len(NUM + CAT), -1)
        np.testing.assert_array_equal(values[:len(NUM)].T, expected[NUM].to_numpy())
        for j, key in enumerate(CAT):
            codes = values[len(NUM)+j].astype(int)
            np.testing.assert_array_equal(np.array(self.data["levels"][key])[codes], expected[key])

    def test_every_explanation(self):
        with np.load(OUT / "validation.npz", allow_pickle=False) as saved:
            for name, model in self.data["models"].items():
                score = unpack(model["scores"], "<f8")
                terms = unpack(model["terms"], "<f4").reshape(len(NUM + CAT), -1)
                np.testing.assert_array_equal(score, saved[name])
                estimate = expit(model["base"] + terms.sum(axis=0, dtype=np.float64))
                np.testing.assert_allclose(estimate, score, atol=1e-6, rtol=0)
                np.testing.assert_allclose(np.abs(terms).mean(axis=1, dtype=np.float64),
                                           model["importance"], atol=1e-7, rtol=0)

    def test_queue_membership(self):
        masks = []
        for name, model in self.data["models"].items():
            prob = unpack(model["scores"], "<f8")
            order = unpack(model["order"], "<u4")
            np.testing.assert_array_equal(order, np.lexsort((self.ids, -prob)))
            for budget, row in self.report["models"][name]["curve"].items():
                size = len(order) * int(budget) // 10000
                self.assertEqual(size, row["k"])
                self.assertEqual(self.labels[order[:size]].sum(), row["tp"])
                if budget == "100":
                    masks.append(set(order[:size]))
        self.assertEqual(len(masks[0] ^ masks[1]), 870)
