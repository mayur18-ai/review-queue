"""Get the pinned BAF Base CSV and materialize only development months."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from zipfile import ZipFile

import duckdb

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CSV = DATA / "Base.csv"
DEV = DATA / "development.parquet"
URL = ("https://api.kaggle.com/v1/datasets/download/sgpjesus/"
       "bank-account-fraud-dataset-neurips-2022/Base.csv?datasetVersionNumber=2")
DIGEST = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    DATA.mkdir(exist_ok=True)
    if not CSV.exists():
        download = DATA / "Base.download"
        if not download.exists():
            with urllib.request.urlopen(URL, timeout=180) as src, download.with_suffix(".part").open("wb") as out:
                shutil.copyfileobj(src, out)
            download.with_suffix(".part").replace(download)
        candidate = DATA / "Base.csv.part"
        with ZipFile(download) as z:
            if z.getinfo("Base.csv").file_size != 213427735:
                raise ValueError("Unexpected version of Base.csv")
            with z.open("Base.csv") as src, candidate.open("wb") as out:
                shutil.copyfileobj(src, out)
        if sha(candidate) != DIGEST:
            raise ValueError("Unexpected CSV checksum")
        candidate.replace(CSV)
    if sha(CSV) != DIGEST:
        raise ValueError("Base.csv differs from the pinned Kaggle version")
    with duckdb.connect(config={"threads": 4}) as con:
        # Sequential import preserves source order for a reproducible tie breaker.
        con.execute("""CREATE TEMP TABLE dev AS
            SELECT * FROM (
                SELECT row_number() OVER () AS case_id, *
                FROM read_csv_auto(?, parallel=false)
            ) WHERE month BETWEEN 0 AND 6""", [str(CSV)])
        counts = con.execute("""SELECT month, count(*), sum(fraud_bool)
            FROM dev GROUP BY month ORDER BY month""").fetchall()
        if [m for m, _, _ in counts] != list(range(7)) or sum(n for _, n, _ in counts) != 903157:
            raise ValueError("Unexpected month distribution")
        if con.execute("SELECT count(*) FROM dev WHERE fraud_bool IS NULL OR fraud_bool NOT IN (0,1)").fetchone()[0]:
            raise ValueError("Invalid development labels")
        con.table("dev").write_parquet(str(DEV), compression="zstd")
    manifest = dict(source=URL, csv_sha256=DIGEST, development_sha256=sha(DEV),
                    counts=[dict(month=m, n=n, positives=p) for m,n,p in counts])
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(counts)


if __name__ == "__main__":
    prepare()
