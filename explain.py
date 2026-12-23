"""Compute local explanations offline and verify them against the saved scores."""
import base64
import gzip
import json

import joblib
import numpy as np
from scipy.special import expit

from train import CAT, NUM, OUT, RESULTS, development, features, sha, curve


def group_columns(transform):
    """Undo one-hot expansion and associate imputation indicators with their fields."""
    indicators = transform.named_transformers_["numbers"][0].indicator_.features_
    groups = list(range(len(NUM))) + list(indicators)
    enc = transform.named_transformers_["categories"]
    if enc.drop is not None:
        raise ValueError("This export requires full one-hot encoding")
    for j, levels in enumerate(enc.categories_):
        groups.extend([len(NUM) + j] * len(levels))
    if len(groups) != len(transform.get_feature_names_out()):
        raise ValueError("Unexpected transformer output")
    return groups


def contributions(bundle, x, center=None):
    model, sigmoid = bundle["model"], bundle["sigmoid"]
    if bundle["kind"] == "lightgbm":
        shap = model.booster_.predict(x, pred_contrib=True, num_threads=6)
        base = float(shap[0, -1])
        np.testing.assert_allclose(shap[:, -1], base, rtol=0, atol=1e-10)
        terms = shap[:, :-1]
    elif bundle["kind"] == "logistic" and center is not None:
        weights = model.coef_[0]
        base = float(model.intercept_[0] + center @ weights)
        terms = (x - center) * weights
    else:
        raise ValueError("Missing baseline or unsupported model")
    # Platt scaling is affine in log-odds. Its intercept belongs only to the base.
    slope = float(sigmoid.coef_[0, 0])
    grouped = np.zeros((x.shape[0], len(NUM) + len(CAT)))
    for j, field in enumerate(group_columns(bundle["transform"])):
        grouped[:, field] += terms[:, j] * slope
    return base * slope + float(sigmoid.intercept_[0]), grouped


def training_center(transform, fit):
    total = 0
    for start in range(0, len(fit), 50000):
        x = transform.transform(features(fit.iloc[start:start+50000]))
        total += x.sum(axis=0, dtype=np.float64)
    return total / len(fit)


def pack(a, dtype):
    # Column-major storage groups similar values for compression.
    raw = np.asarray(a, dtype=dtype).tobytes(order="F")
    return base64.b64encode(gzip.compress(raw, compresslevel=3, mtime=0)).decode("ascii")


def export():
    report = json.loads((RESULTS / "validation.json").read_text())
    df, manifest = development()
    if report["validation_month"] != 6 or report["csv_sha256"] != manifest["csv_sha256"]:
        raise ValueError("Expected the month 6 BAF run")
    if report["features"] != NUM + CAT or report["counts"] != manifest["counts"]:
        raise ValueError("Training and explanation schemas differ")
    fit, valid = df[df.month <= 4], df[df.month == 6]
    if len(fit) != report["fit_rows"] or len(valid) != report["n"]:
        raise ValueError("Unexpected split sizes")
    ids, labels = valid.case_id.to_numpy(), valid.fraud_bool.to_numpy()
    saved = OUT / "validation.npz"
    if sha(saved) != report["scores_sha256"]:
        raise ValueError("Scores changed since training")
    data = features(valid)
    values = data[NUM].to_numpy(dtype=np.float32)
    levels = {}
    for field in CAT:
        levels[field], codes = np.unique(data[field].to_numpy(), return_inverse=True)
        levels[field] = levels[field].tolist()
        values = np.column_stack([values, codes.astype(np.float32)])
    payload = dict(ids=pack(ids, "<u4"), labels=pack(labels, "u1"),
                   levels=levels, values=pack(values, "<f4"), models={})
    summary = {"scores_sha256":report["scores_sha256"], "n":len(valid), "models":{}}
    with np.load(saved, allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores["case_id"], ids)
        np.testing.assert_array_equal(scores["label"], labels)
        for name in ("lightgbm", "logistic"):
            stats = report["models"][name]
            path = OUT / (name + ".joblib")
            if sha(path) != stats["model_sha256"]:
                raise ValueError("Training artifacts do not match")
            bundle = joblib.load(path)
            if bundle["source"] != manifest["csv_sha256"] or bundle["kind"] != name:
                raise ValueError("Unexpected model")
            transform = bundle["transform"]
            center = training_center(transform, fit) if name == "logistic" else None
            base, terms = contributions(bundle, transform.transform(data), center)
            p = scores[name]
            np.testing.assert_allclose(expit(base + terms.sum(axis=1)), p, rtol=0, atol=1e-10)
            if curve(ids, labels, p) != stats["curve"]:
                raise ValueError("Queue statistics do not match")
            encoded = terms.astype("<f4")
            reconstructed = expit(base + encoded.sum(axis=1, dtype=np.float64))
            error = float(np.max(np.abs(p - reconstructed)))
            if not np.isfinite(error) or error > 1e-6:
                raise ValueError("Export precision too low")
            order = np.lexsort((ids, -p))
            global_importance = np.abs(terms).mean(axis=0).tolist()
            meta = dict(base=base, importance=global_importance, max_error=error)
            summary["models"][name] = meta
            payload["models"][name] = dict(**meta, order=pack(order, "<u4"),
                                           scores=pack(p, "<f8"), terms=pack(encoded, "<f4"))
            print(name, "max probability error", error, "top case", ids[order[0]], flush=True)
    target = OUT / "explanations.json"
    target.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf8")
    summary["payload_sha256"] = sha(target)
    (RESULTS / "explanations.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("Dashboard data bytes", target.stat().st_size)


if __name__ == "__main__":
    export()
