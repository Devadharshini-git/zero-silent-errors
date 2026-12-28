"""Step 2 (no GPU): fit on calibration evidence, report on unseen test evidence.

python evaluate.py --calib runs/calib.jsonl --test runs/test.jsonl
"""
import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zse.decide import FEATURES, decide, fit, upper_error_bound

ABLATIONS = {
    "token probability only": ["min_prob", "mean_prob"],
    "prompt agreement only": ["agreement", "none_share"],
    "crop re-read only": ["crop_agree", "ocr_found"],
    "all signals": FEATURES,
}


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def summarise(rows, cal):
    results = [(r, *decide(r, cal)) for r in rows]
    acc = [r for r, s, _, _ in results if s == "accept"]
    wrong = sum(1 - r["correct"] for r in acc)
    n = len(results)
    return results, {
        "n": n, "accepted": len(acc), "wrong": wrong,
        "coverage": len(acc) / n if n else 0.0,
        "accuracy": (len(acc) - wrong) / len(acc) if acc else None,
        "review": sum(s == "review" for _, s, _, _ in results) / n if n else 0.0,
        "abstain": sum(s == "abstain" for _, s, _, _ in results) / n if n else 0.0,
        "bound": upper_error_bound(wrong, len(acc)),
    }


def row(label, m):
    acc = "-" if m["accuracy"] is None else f"{m['accuracy']:.1%}"
    return (f"| {label} | {m['n']} | {m['coverage']:.1%} | {acc} | {m['wrong']} | "
            f"{m['review']:.1%} | {m['abstain']:.1%} |")


HEAD = ("| {} | answers | accepted | accuracy of accepted | wrong accepted | review | abstain |\n"
        "|---|---|---|---|---|---|---|")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--target-error", type=float, default=0.02)
    p.add_argument("--out", default="runs/report")
    a = p.parse_args()
    calib, test = load(a.calib), load(a.test)
    overlap = {r["doc_id"] for r in calib} & {r["doc_id"] for r in test}
    if overlap:
        raise SystemExit(f"Leak: {len(overlap)} documents are in both calibration and test.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    readers = sorted({r["reader"] for r in calib + test})

    cal = fit(calib, a.target_error)
    joblib.dump(cal, out / "calibrator.joblib")
    results, overall = summarise(test, cal)

    md = ["# Results", f"Reader: {', '.join(readers)}"]
    if any("fake" in r for r in readers):
        md.append("**PIPELINE TEST ONLY. These are not Patram results.**")
    md += [f"Target error among accepted: {a.target_error:.1%}. Threshold: {cal['threshold']:.3f}.",
           f"Test 95% upper error bound among accepted: {overall['bound']:.1%}.",
           f"Raw reader accuracy (no filtering): {sum(r['correct'] for r in test) / len(test):.1%}.",
           "", HEAD.format("set"), row("all test", overall), "", HEAD.format("condition")]
    for c in sorted({r["condition"] for r in test}):
        md.append(row(c, summarise([r for r in test if r["condition"] == c], cal)[1]))

    md += ["", "## Trade-off", HEAD.format("target error")]
    for t in (0.005, 0.01, 0.02, 0.05, 0.10):
        md.append(row(f"{t:.1%}", summarise(test, fit(calib, t))[1]))

    md += ["", "## Which signals help", HEAD.format("signals (hard rules on)")]
    plt.figure(figsize=(6, 4))
    for name, feats in ABLATIONS.items():
        c = fit(calib, a.target_error, feats)
        md.append(row(name, summarise(test, c)[1]))
        ranked = sorted(((s, r["correct"]) for r, _, s, _ in summarise(test, {**c, "threshold": 0})[0]
                         if s > 0), reverse=True)
        xs, ys, good = [], [], 0
        for i, (_, ok) in enumerate(ranked, 1):
            good += ok
            xs.append(1 - i / len(test))
            ys.append(good / i)
        plt.plot(xs, ys, label=name)
    plt.xlabel("share sent to a person")
    plt.ylabel("accuracy among accepted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "tradeoff.png", dpi=150)
    md += ["", "![trade-off](tradeoff.png)"]
    (out / "report.md").write_text("\n".join(md) + "\n")

    with (out / "failures.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "doc_id", "condition", "field", "truth", "answer", "status", "reason", "score"])
        for r, status, score, reason in results:
            silent = status == "accept" and not r["correct"]
            if silent or (status != "accept" and r["correct"] and r["truth"] is not None):
                w.writerow(["SILENT ERROR" if silent else "needless review", r["doc_id"], r["condition"],
                            r["field"], r["truth"], r["answer"], status, reason, f"{score:.3f}"])
    print("\n".join(md[:12]))
    print(f"\nWrote {out}/report.md, tradeoff.png, failures.csv, calibrator.joblib")


if __name__ == "__main__":
    main()
