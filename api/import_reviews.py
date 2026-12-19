"""Build local review databases from existing cluster assignments."""

import csv
import hashlib
import json
import uuid
from pathlib import Path

from deepcase_x.exp3 import save

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def export(folder, exp, rows, digest):
    if not rows:
        return
    name = str(folder.relative_to(ROOT))
    key = hashlib.sha256(name.encode() + digest).hexdigest()
    out = DATA / "monitor-reviews" / key
    if (out / "report.json").exists():
        return
    for row in rows:
        if row["cluster"] < 0:
            row["cluster"] = None
        row.update(
            phase="review", status="noise" if row["cluster"] is None else "clustered"
        )
    out.mkdir(parents=True)
    save(
        out,
        {
            "run_id": uuid.uuid4().hex,
            "experiment": f"EXP-{exp}",
            "run": folder.name,
            "source": name,
            "device": "archive",
            "best_epoch": None,
            "sampled": [0, 0, len(rows), 0],
        },
        rows,
        [],
    )
    print(name, len(rows))


def main():
    for path in DATA.glob("*/events.csv"):
        if not (path.parent / "report.json").exists():
            continue
        with path.open() as f:
            rows = [
                {
                    "input_line": int(r["input_line"]),
                    "timestamp": int(r["timestamp"]),
                    "user": r["user"],
                    "source": r["source"],
                    "destination": r["destination"],
                    "category": r["category"],
                    "nll": float(r["nll"]),
                    "cluster": int(r["cluster"]),
                }
                for r in csv.DictReader(f)
                if r["flagged"] == "True"
            ]
        export(path.parent, 2, rows, hashlib.sha256(path.read_bytes()).digest())
    for path in (ROOT / "experiments/runs").rglob("embedding-clusters.json"):
        payload = json.loads(path.read_text())
        raw = (path.parent / "event-review.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != payload["review_sha256"]:
            raise ValueError(path)
        ids = {a["input_line"]: a["cluster_id"] for a in payload["assignments"]}
        rows = [
            {
                "input_line": r["input_line"],
                "timestamp": r["timestamp"],
                "user": r["source_user"],
                "source": r["source_computer"],
                "destination": r["destination_computer"],
                "category": str(r["event_category_id"]),
                "novelty": r["novelty_score"],
                "cluster": ids[r["input_line"]],
            }
            for r in json.loads(raw)["events"]
        ]
        export(path.parent, 1, rows, hashlib.sha256(path.read_bytes()).digest())


if __name__ == "__main__":
    main()
