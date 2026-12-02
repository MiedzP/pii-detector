"""Entity-level scoring (exact span + type) with document-level bootstrap CIs."""
from __future__ import annotations
import numpy as np
from .synth import PII_TYPES


def _counts(pred, gold, types):
    p = {s for s in pred if s[2] in types}
    g = {s for s in gold if s[2] in types}
    return len(p & g), len(p - g), len(g - p)  # tp, fp, fn


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f


def score(detector, docs, types=PII_TYPES, n_boot=1000, seed=0):
    per_doc = np.array([_counts(detector.detect(d.text), d.spans, set(types)) for d in docs])
    tp, fp, fn = per_doc.sum(axis=0)
    p, r, f = _prf(tp, fp, fn)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(docs), len(docs))
        boots.append(_prf(*per_doc[idx].sum(axis=0)))
    b = np.array(boots)
    lo, hi = np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
    return {"precision": p, "recall": r, "f1": f, "n_true": int(tp + fn), "n_pred": int(tp + fp),
            "ci": {"precision": (lo[0], hi[0]), "recall": (lo[1], hi[1]), "f1": (lo[2], hi[2])}}


def score_by_type(detector, docs, types=PII_TYPES):
    out = {}
    for t in types:
        c = np.array([_counts(detector.detect(d.text), d.spans, {t}) for d in docs]).sum(axis=0)
        p, r, f = _prf(*c)
        out[t] = {"precision": p, "recall": r, "f1": f, "n_true": int(c[0] + c[2])}
    return out
