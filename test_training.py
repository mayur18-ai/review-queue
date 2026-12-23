import json
import unittest
import duckdb
import joblib
import numpy as np
import pandas as pd

from train import NUM, CAT, MISSING, OUT, RESULTS, curve, development, features, predict, sha, split


class Protocol(unittest.TestCase):
    def test_exclusions(self):
        self.assertFalse(set(NUM + CAT) & set("case_id month fraud_bool employment_status customer_age income device_fraud_count proposed_credit_limit credit_risk_score".split()))

    def test_cutoff(self):
        with self.assertRaises(ValueError):
            split(None, 0, 7)

    def test_missing_codes(self):
        df = pd.DataFrame([{k: -1 for k in NUM + CAT}])
        x = features(df)
        self.assertTrue(x[MISSING].isna().all().all())
        self.assertEqual(x.velocity_6h.iloc[0], -1)

    def test_ties_by_numeric_id(self):
        ids = np.arange(200, 0, -1)
        labels = (ids == 1).astype(int)
        self.assertEqual(curve(ids, labels, np.zeros(200))["50"]["tp"], 1)


@unittest.skipUnless((OUT / "validation.npz").exists(), "Train locally for artifact verification")
class Replay(unittest.TestCase):
    def test_predictions_and_all_budgets(self):
        report = json.loads((RESULTS / "validation.json").read_text())
        self.assertEqual(sha(OUT / "validation.npz"), report["scores_sha256"])
        df, _ = development()
        v = df[df.month == 6]
        with np.load(OUT / "validation.npz", allow_pickle=False) as saved, duckdb.connect() as db:
            np.testing.assert_array_equal(saved["case_id"], v.case_id)
            np.testing.assert_array_equal(saved["label"], v.fraud_bool)
            self.assertEqual(len(v), report["n"])
            self.assertEqual(int(v.fraud_bool.sum()), report["positives"])
            for name in ("logistic", "lightgbm"):
                stats = report["models"][name]
                model_file = OUT / (name + ".joblib")
                self.assertEqual(sha(model_file), stats["model_sha256"])
                np.testing.assert_allclose(predict(joblib.load(model_file), v), saved[name], atol=1e-12, rtol=0)
                cases = pd.DataFrame(dict(case_id=saved["case_id"], score=saved[name], label=saved["label"]))
                db.register("cases", cases)
                # Independent SQL recount of the whole validation batch.
                rows = db.execute("""
                    WITH ranks AS (
                        SELECT row_number() OVER (ORDER BY score DESC, case_id) AS pos,
                               count(*) OVER () AS n, label FROM cases
                    ), reviewed AS (
                        SELECT pos, label, bps, n*bps//10000 AS k
                        FROM ranks CROSS JOIN range(50,501,50) AS budget(bps)
                    )
                    SELECT bps, k,
                           count(*) FILTER (WHERE pos<=k AND label=1) AS tp,
                           count(*) FILTER (WHERE pos<=k AND label=0) AS fp,
                           count(*) FILTER (WHERE pos>k AND label=1) AS fn,
                           count(*) FILTER (WHERE pos>k AND label=0) AS tn
                    FROM reviewed GROUP BY k, bps ORDER BY bps
                """).fetchall()
                self.assertEqual(len(rows), 10)
                for bps, *counts in rows:
                    d = stats["curve"][str(bps)]
                    self.assertEqual(counts, [d[k] for k in ["k","tp","fp","fn","tn"]])
                    self.assertAlmostEqual(d["precision"], d["tp"]/d["k"])
                    self.assertAlmostEqual(d["recall"], d["tp"]/report["positives"])
