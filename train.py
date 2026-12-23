"""Fit on months 0–4, calibrate on 5, compare on 6. Never load month 7."""
import json
from pathlib import Path
import warnings

import duckdb
import joblib
from lightgbm import LGBMClassifier
import numpy as np
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from prepare import ROOT, DATA, DEV, DIGEST, sha

OUT = ROOT / "artifacts"
RESULTS = ROOT / "results"
CAT = ["payment_type", "housing_status", "source", "device_os"]
MISSING = ["prev_address_months_count", "current_address_months_count", "bank_months_count",
           "session_length_in_minutes", "device_distinct_emails_8w", "intended_balcon_amount"]
NUM = MISSING + ["name_email_similarity", "days_since_request", "zip_count_4w",
    "velocity_6h", "velocity_24h", "velocity_4w", "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w", "email_is_free", "phone_home_valid",
    "phone_mobile_valid", "has_other_cards", "foreign_request", "keep_alive_session"]
GRID = {"logistic": [0.001, 0.1], "lightgbm": [100, 220]}


def development():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    if manifest["csv_sha256"] != DIGEST or manifest["development_sha256"] != sha(DEV):
        raise ValueError("Check pinned dataset and rerun prepare.py")
    with duckdb.connect(config={"threads": 4}) as con:
        df = con.execute("SELECT case_id, month, fraud_bool, " + ", ".join(NUM + CAT) +
                         " FROM read_parquet(?) ORDER BY case_id", [str(DEV)]).df()
    if set(df.month.unique()) != set(range(7)) or not df.case_id.is_unique:
        raise ValueError("Invalid development split or case IDs")
    if not df.fraud_bool.isin([0, 1]).all():
        raise ValueError("Unexpected labels")
    return df, manifest


def features(df):
    x = df[NUM + CAT].copy()
    x[NUM] = x[NUM].astype("float32")
    x[MISSING] = x[MISSING].mask(x[MISSING] < 0)
    return x


def split(df, first, last):
    if not 0 <= first <= last <= 6:
        raise ValueError("Only development months are permitted")
    batch = df.loc[df.month.between(first, last)]
    return features(batch), batch.fraud_bool.to_numpy(), batch.case_id.to_numpy()


def preprocessor():
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUM),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                     dtype=np.float32), CAT)])


def estimator(kind, value):
    if kind == "logistic":
        return LogisticRegression(C=value, max_iter=400, tol=1e-6)
    return LGBMClassifier(n_estimators=value, learning_rate=0.055, num_leaves=24,
                          min_child_samples=150, reg_lambda=2, random_state=42,
                          n_jobs=6, deterministic=True, force_col_wise=True, verbosity=-1)


def margin(model, x):
    if isinstance(model, LogisticRegression):
        return model.decision_function(x)
    return model.booster_.predict(x, raw_score=True, num_threads=6)


def calibrate(model, scores, labels):
    sigmoid = LogisticRegression(C=1000, tol=1e-9).fit(scores[:, None], labels)
    if sigmoid.coef_[0, 0] <= 0:
        raise ValueError("Calibration would reverse the ranking")
    model["sigmoid"] = sigmoid


def predict(bundle, df):
    scores = margin(bundle["model"], bundle["transform"].transform(features(df)))
    return bundle["sigmoid"].predict_proba(scores[:, None])[:, 1]


def curve(ids, labels, probabilities):
    if len(set(ids)) != len(ids) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid scores or IDs")
    order = np.lexsort((ids, -probabilities))
    total = int(labels.sum())
    cumulative = np.r_[0, labels[order].cumsum()]
    rows = {}
    for bps in range(50, 501, 50):
        k = len(ids) * bps // 10000
        tp = int(cumulative[k])
        rows[str(bps)] = dict(k=k, tp=tp, fp=k-tp, fn=total-tp, tn=len(ids)-k-total+tp,
                              precision=tp/k if k else None, recall=tp/total if total else None)
    return rows


def train():
    OUT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    df, manifest = development()
    x, y, _ = split(df, 0, 3)
    xt, yt, _ = split(df, 4, 4)
    preprocessing = preprocessor()
    a = preprocessing.fit_transform(x)
    b = preprocessing.transform(xt)
    tuning, selected = {}, {}
    for kind, grid in GRID.items():
        tuning[kind] = []
        for value in grid:
            model = estimator(kind, value).fit(a, y)
            ap = float(average_precision_score(yt, margin(model, b)))
            print("Month 4", kind, value, "AP", round(ap, 6), flush=True)
            tuning[kind].append(dict(value=value, average_precision=ap))
        selected[kind] = max(tuning[kind], key=lambda row: row["average_precision"])["value"]
    del x, xt, a, b, preprocessing, model
    x, y, _ = split(df, 0, 4)
    xc, yc, _ = split(df, 5, 5)
    xv, yv, ids = split(df, 6, 6)
    preprocessing = preprocessor()
    a = preprocessing.fit_transform(x)
    c = preprocessing.transform(xc)
    v = preprocessing.transform(xv)
    report = dict(dataset="BAF Base v2", csv_sha256=DIGEST, counts=manifest["counts"],
                  features=NUM+CAT, tuning=tuning, selected=selected, fit_rows=len(y),
                  calibration_rows=len(yc), validation_month=6, n=len(yv), positives=int(yv.sum()),
                  models={}, budget_bps=100, holdout_month=7)
    saved = dict(case_id=ids, label=yv)
    for kind, param in selected.items():
        model = estimator(kind, param).fit(a, y)
        bundle = dict(model=model, transform=preprocessing, kind=kind, source=DIGEST)
        calibrate(bundle, margin(model, c), yc)
        raw = margin(model, v)
        p = bundle["sigmoid"].predict_proba(raw[:, None])[:, 1]
        path = OUT / (kind + ".joblib")
        joblib.dump(bundle, path, compress=3)
        # Only load files created by this run.
        restored = predict(joblib.load(path), xv)
        np.testing.assert_allclose(p, restored, atol=1e-12, rtol=0)
        saved[kind] = p
        report["models"][kind] = dict(
            model_sha256=sha(path), average_precision=float(average_precision_score(yv, p)),
            brier_before=float(brier_score_loss(yv, expit(raw))),
            brier=float(brier_score_loss(yv, p)), curve=curve(ids, yv, p))
        print("Month 6", kind, report["models"][kind]["curve"]["100"], flush=True)
    np.savez_compressed(OUT / "validation.npz", **saved)
    report["scores_sha256"] = sha(OUT / "validation.npz")
    report["preferred_at_1pct"] = max(selected, key=lambda k: report["models"][k]["curve"]["100"]["tp"])
    (RESULTS / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    warnings.simplefilter("error", ConvergenceWarning)
    with threadpool_limits(limits=2, user_api="blas"):
        train()
