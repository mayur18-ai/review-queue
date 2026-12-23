"""One frozen-policy evaluation of the last month. Emit only aggregate counts."""
import json
import math
import duckdb
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss
from prepare import CSV, sha
from train import RESULTS, OUT, NUM, CAT, predict


def rate(x, n, minimum):
    if n < minimum:
        return None
    z = 1.95996398454
    p = x / n
    d = 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    width = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [p, max(0, mid-width), min(1, mid+width)]


def metrics(labels, flag, policy):
    pos = int(labels.sum())
    neg = len(labels) - pos
    tp = int(labels[flag].sum())
    k = int(flag.sum())
    fp = k - tp
    return dict(n=len(labels), positives=pos, negatives=neg, k=k, tp=tp, fp=fp,
                tn=neg-fp, fn=pos-tp, precision=tp/k if k else None,
                recall=rate(tp, pos, policy["min_positives"]),
                fpr=rate(fp, neg, policy["min_negatives"]))


def evaluate(ids, labels, ages, p, policy):
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability")
    k = len(p)*policy["budget_bps"]//10000
    flag = np.zeros(len(p), dtype=bool)
    flag[np.lexsort((ids, -p))[:k]] = True
    result = metrics(labels, flag, policy)
    result.update(average_precision=float(average_precision_score(labels,p)),
                  brier=float(brier_score_loss(labels,p)), groups=[])
    edges = policy["age_bins"]
    for i, low in enumerate(edges):
        high = edges[i+1] if i+1 < len(edges) else None
        mask = (ages >= low) & (ages < (high or np.inf))
        group = metrics(labels[mask], flag[mask], policy)
        group["band"] = f"{low}+" if high is None else (f"{low}–{high-1}" if low else f"Under {high}")
        result["groups"].append(group)
    for field in ["n", "positives", "negatives", "k", "tp", "fp", "tn", "fn"]:
        if sum(g[field] for g in result["groups"]) != result[field]:
            raise ValueError("Incomplete group coverage")
    return result


def main():
    dest = RESULTS / "holdout.json"
    if dest.exists():
        raise SystemExit("The final report already exists. Use the saved aggregates.")
    lock = RESULTS / "policy.json"
    policy = json.loads(lock.read_text(encoding="utf8"))
    if sha(CSV) != policy["csv_sha256"] or sha(RESULTS/"validation.json") != policy["validation_sha256"]:
        raise ValueError("Dataset or validation snapshot changed")
    models = {}
    for name, digest in policy["artifacts"].items():
        path = OUT/(name+".joblib")
        if sha(path) != digest:
            raise ValueError("Frozen model changed")
        models[name] = joblib.load(path)
    with duckdb.connect(config={"threads":4}) as con:
        data = con.execute("""SELECT * FROM (SELECT row_number() OVER () AS case_id, *
          FROM read_csv_auto(?,parallel=false)) WHERE month=? ORDER BY case_id""",
                           [str(CSV),policy["holdout"]]).df()
    if not data.fraud_bool.isin([0,1]).all() or not data.case_id.is_unique or data.empty:
        raise ValueError("Invalid final cohort")
    x = data[NUM + CAT]
    scores = {name:predict(bundle,x) for name,bundle in models.items()}
    report = dict(policy_sha256=sha(lock), month=policy["holdout"], budget_bps=policy["budget_bps"],
                  primary=policy["primary"], models={})
    for name, p in scores.items():
        report["models"][name] = evaluate(data.case_id.to_numpy(),data.fraud_bool.to_numpy(),
                                          data.customer_age.to_numpy(),p,policy)
    raw = json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False).encode("utf8")
    with dest.open("xb") as stream:
        stream.write(raw)
    print(raw.decode("utf8"))


if __name__ == "__main__":
    main()
