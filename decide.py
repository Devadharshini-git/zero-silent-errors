"""Turn evidence into accept / review / abstain."""
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["agreement", "none_share", "crop_agree", "ocr_found", "min_prob", "mean_prob",
            "arithmetic", "sharpness", "skew"]


def matrix(rows, features=FEATURES):
    return np.array([[float(r[f]) for f in features] for r in rows])


def hard_rule(r):
    """Rules no score can override. Returns (status, reason) or None."""
    if r["norm"] == "NONE":
        return "abstain", "reader says the field is not there"
    if not r["format_ok"]:
        return "abstain", "answer is not a clean amount"
    if r["agreement"] < 0.5:
        return "abstain", "prompts all disagree"
    if r["injection"]:
        return "review", "page contains instruction-like text"
    if r["arithmetic"] == -1:
        return "review", "amounts do not add up"
    return None


def upper_error_bound(errors, n, confidence=0.95):
    """Clopper-Pearson: the true error rate is below this, with the given confidence."""
    if n == 0 or errors >= n:
        return 1.0
    return float(beta.ppf(confidence, errors + 1, n - errors))


def pick_threshold(scores, correct, target_error):
    """Most permissive threshold whose error bound stays within target. inf = accept nothing."""
    best = float("inf")
    for t in sorted(set(scores), reverse=True):
        kept = [c for s, c in zip(scores, correct) if s >= t]
        if upper_error_bound(len(kept) - sum(kept), len(kept)) <= target_error:
            best = float(t)
    return best


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def fit(rows, target_error=0.02, features=FEATURES):
    """rows need 'correct' and 'doc_id'. Threshold uses out-of-fold scores, split by document."""
    rows = [r for r in rows if hard_rule(r) is None]
    y = np.array([int(r["correct"]) for r in rows])
    groups = [r["doc_id"] for r in rows]
    if len(set(y)) < 2 or len(set(groups)) < 5:
        raise ValueError("Calibration needs 5+ documents with both right and wrong answers.")
    X = matrix(rows, features)
    scores = np.zeros(len(rows))
    for train, test in GroupKFold(5).split(X, y, groups):
        if len(set(y[train])) < 2:
            scores[test] = y[train][0]
            continue
        scores[test] = _model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return {"model": _model().fit(X, y), "features": features, "target_error": target_error,
            "threshold": pick_threshold(list(scores), list(y), target_error)}


def decide(record, calibrator):
    """Returns (status, score, reason). Without a calibrator nothing is ever accepted."""
    rule = hard_rule(record)
    if rule:
        return rule[0], 0.0, rule[1]
    if calibrator is None:
        return "review", 0.0, "no calibrator loaded"
    score = float(calibrator["model"].predict_proba(matrix([record], calibrator["features"]))[0, 1])
    if score >= calibrator["threshold"]:
        return "accept", score, "passed all checks"
    return "review", score, "confidence below threshold"
