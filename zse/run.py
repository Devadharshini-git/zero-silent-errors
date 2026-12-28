"""Step 1 (GPU): read documents and save the evidence. Safe to stop and restart.

python run.py --data cord:validation --out runs/calib.jsonl
python run.py --data stress/calib    --out runs/calib.jsonl
"""
import argparse
import json
from pathlib import Path

from zse import data
from zse.fields import NONE, normalise
from zse.reader import make_reader
from zse.signals import collect


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="cord:<split> or a folder with manifest.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--reader", choices=["patram", "fake"], default="patram")
    p.add_argument("--load-4bit", action="store_true")
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["doc_id"] for l in out.read_text().splitlines()}
    docs = data.cord(a.data.split(":")[1], a.limit) if a.data.startswith("cord:") else data.manifest(a.data, a.limit)
    reader = make_reader(a.reader, a.load_4bit)

    for doc_id, condition, image, truth in docs:
        if doc_id in done:
            continue
        lines = []
        for r in collect(reader, image):
            if r["field"] not in truth:   # truth unknown: used for checks, not scored
                continue
            true = truth[r["field"]]
            expected = NONE if true is None else normalise(true)
            r.update(doc_id=doc_id, condition=condition, truth=true, reader=reader.name,
                     correct=int(r["norm"] == expected))
            lines.append(json.dumps(r))
        if lines:
            with out.open("a") as f:      # one write per document, so restarts are clean
                f.write("\n".join(lines) + "\n")
        print(doc_id, f"{len(lines)} fields")


if __name__ == "__main__":
    main()
