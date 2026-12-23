"""Build the standalone teaching example and the trained-model report."""
import json
import base64
import hashlib
import gzip
import shutil
import sys
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parent
QUERY = (ROOT / "backtest.sql").read_text(encoding="utf8")


def database():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE scores (
            case_id TEXT PRIMARY KEY NOT NULL, month INTEGER NOT NULL,
            score REAL NOT NULL CHECK(score BETWEEN 0 AND 1)
        ) STRICT;
        CREATE TABLE outcomes (
            case_id TEXT PRIMARY KEY NOT NULL REFERENCES scores,
            label INTEGER NOT NULL CHECK(label IN (0,1))
        ) STRICT;
    """)
    return db


def evaluate(db, bps):
    if type(bps) is not int or not 0 <= bps <= 10000:
        raise ValueError("Expected an integer budget from 0 to 10,000 basis points")
    if db.execute("SELECT 1 FROM scores LEFT JOIN outcomes USING(case_id) "
                  "WHERE label IS NULL LIMIT 1").fetchone():
        raise ValueError("Incomplete outcomes for this replay")
    for row in db.execute(QUERY, {"bps": bps}):
        d = dict(row)
        d["base_rate"] = d["positives"] / d["n"]
        d["precision"] = d["tp"] / d["k"] if d["k"] else None
        d["recall"] = d["tp"] / d["positives"] if d["positives"] else None
        yield d


def example():
    # Deliberate outcome positions let a learner verify the results by hand.
    positions = {1: {1, 2, 4, 6, 9, 10, 13, 19, 34, 88},
                 2: {1, 3, 7, 12, 15, 16, 20, 25, 39, 52, 93, 230}}
    db = database()
    for month, positives in positions.items():
        for rank in range(1, 1001):
            case = f"{month}-{rank * 173 % 1009:04d}"
            db.execute("INSERT INTO scores VALUES (?,?,?)", (case, month, 1 - rank/1001))
            db.execute("INSERT INTO outcomes VALUES (?,?)", (case, int(rank in positives)))
    return db


def preview_rows(raw, fields):
    data = json.loads(raw)
    def array(value, char):
        return memoryview(gzip.decompress(base64.b64decode(value))).cast(char)
    ids = array(data["ids"], "I")
    labels = array(data["labels"], "B")
    rows = {}
    for name, model in data["models"].items():
        impact = array(model["terms"], "f")
        probability = array(model["scores"], "d")
        rows[name] = []
        for i in array(model["order"], "I")[:6]:
            j = max(range(len(fields)), key=lambda k: abs(impact[k*len(ids)+i]))
            rows[name].append([ids[i],probability[i],fields[j],labels[i]])
    return rows


def tour_data(raw, validation, final):
    """Extract one synthetic example and aggregate metrics for the lightweight tour."""
    payload = json.loads(raw)
    def unpack(value, kind):
        return memoryview(gzip.decompress(base64.b64decode(value))).cast(kind)
    ids = unpack(payload["ids"], "I")
    idx = ids.tolist().index(843402)
    if unpack(payload["labels"], "B")[idx] != 0:
        raise ValueError("Tour case should be a legitimate application")
    cases = {}
    for name, model in payload["models"].items():
        terms = unpack(model["terms"], "f")[idx::len(ids)]
        top = sorted(zip(validation["features"], terms), key=lambda p: -abs(p[1]))[:3]
        cases[name] = dict(score=unpack(model["scores"], "d")[idx],
                           rank=unpack(model["order"], "I").tolist().index(idx) + 1,
                           terms=top)
    curve = validation["models"]["lightgbm"]["curve"]
    return dict(cases=cases, validation=[curve["100"], curve["200"]],
                test=final["models"], n=len(ids))


def main():
    db = example()
    months = {}
    for bps in range(50, 501, 50):
        for result in evaluate(db, bps):
            m = result["month"]
            months.setdefault(m, {"curve": {}, "rows": []})["curve"][bps] = result
    for row in db.execute("""
        SELECT month, case_id, label FROM scores JOIN outcomes USING(case_id)
        ORDER BY month, score DESC, case_id
    """):
        months[row["month"]]["rows"].append([row["case_id"], row["label"]])
    db.close()
    data = json.dumps(months, separators=(",", ":")).replace("<", "\\u003c")
    html = (ROOT / "template.html").read_text(encoding="utf8")
    (ROOT / "example.html").write_text(html.replace("/*SNAPSHOT*/", data), encoding="utf8")
    metrics = ROOT / "results" / "validation.json"
    if metrics.is_file():
        report = json.dumps(json.loads(metrics.read_text(encoding="utf8")), allow_nan=False).replace("<", "\\u003c")
        trained = (ROOT / "comparison.html.in").read_text(encoding="utf8")
        (ROOT / "comparison.html").write_text(trained.replace("/*REPORT*/", report), encoding="utf8")
        assets = ROOT / "artifacts" / "explanations.json"
        snapshot = ROOT / "snapshot"
        summary = json.loads((ROOT / "results/explanations.json").read_text())
        raw = assets.read_bytes() if assets.exists() else b"".join(
            (snapshot/f"part{j}.bin").read_bytes() for j in range(5))
        if (hashlib.sha256(raw).hexdigest() != summary["payload_sha256"] or
                json.loads(report)["scores_sha256"] != summary["scores_sha256"]):
            raise ValueError("Rebuild explanations for the current validation scores")
        page = (ROOT / "explorer.html.in").read_text(encoding="utf8")
        css = (ROOT / "explorer.css").read_text(encoding="utf8") + (ROOT / "workspace.css").read_text(encoding="utf8")
        css = css.replace("FONT_DATA", base64.b64encode((ROOT / "inter.woff2").read_bytes()).decode())
        js = (ROOT / "explorer.js").read_text(encoding="utf8") + "\n" + (ROOT / "workspace.js").read_text(encoding="utf8")
        final = json.loads((ROOT / "results/holdout.json").read_text(encoding="utf8"))
        samples = preview_rows(raw, json.loads(report)["features"])
        page = page.replace("/*FINAL*/", json.dumps(final)).replace("/*SAMPLES*/", json.dumps(samples))
        page = page.replace("/*STYLE*/", css).replace("/*APP*/", js).replace("/*REPORT*/", report)
        if "--static" in sys.argv:
            site = ROOT / "dist"
            site.mkdir(exist_ok=True)
            snapshot.mkdir(exist_ok=True)
            for j in range(5):
                path = snapshot / f"part{j}.bin"
                path.write_bytes(raw[len(raw)*j//5:len(raw)*(j+1)//5])
                shutil.copyfile(path, site/path.name)
            (site / "index.html").write_text(page.replace("/*PAYLOAD*/", ""), encoding="utf8")
            tour = (ROOT / "tour.html.in").read_text(encoding="utf8")
            data = json.dumps(tour_data(raw, json.loads(report), final), allow_nan=False)
            (site / "tour.html").write_text(tour.replace("/*DATA*/", data.replace("<", "\\u003c")), encoding="utf8")
            shutil.copyfile(ROOT / "inter.woff2", site / "inter.woff2")
            for name in ("Inter-LICENSE.txt","example.html"):
                shutil.copyfile(ROOT/name, site/name)
        page = page.replace("/*PAYLOAD*/", raw.decode().replace("<", "\\u003c"))
        (ROOT / "index.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
