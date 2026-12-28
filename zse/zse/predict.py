"""One document in, one JSON answer per field out.

python predict.py receipt.jpg --calibrator runs/report/calibrator.joblib
"""
import argparse
import json

import joblib
from PIL import Image

from zse.decide import decide
from zse.reader import make_reader
from zse.signals import collect


def predict(reader, image, calibrator):
    out = []
    for r in collect(reader, image):
        status, score, reason = decide(r, calibrator)
        out.append({"field": r["field"], "answer": None if status == "abstain" else r["answer"],
                    "status": status, "score": round(score, 3), "reason": reason})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--calibrator")   # without one, nothing is auto-accepted
    p.add_argument("--reader", choices=["patram", "fake"], default="patram")
    p.add_argument("--load-4bit", action="store_true")
    a = p.parse_args()
    cal = joblib.load(a.calibrator) if a.calibrator else None   # load only your own file
    reader = make_reader(a.reader, load_4bit=a.load_4bit)
    print(json.dumps(predict(reader, Image.open(a.image), cal), indent=2))
