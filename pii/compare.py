"""Compare learned detectors for PERSON and ADDRESS on the same held-out documents."""
from __future__ import annotations
import time
from .synth import make_docs
from .tagger import Tagger
from .detect import Detector
from .evaluate import score, score_by_type

TYPES = ["PERSON", "ADDRESS"]


def candidates(include_spacy: bool = True):
    c = [("logreg", lambda: Tagger("logreg"))]
    c += [(f"mlp-{h}", (lambda h=h: Tagger("mlp", hidden=h))) for h in (16, 64, 256)]
    if include_spacy:
        try:
            from .spacy_ner import SpacyPretrained, SpacyTrained
            c += [("spacy-pretrained", SpacyPretrained), ("spacy-trained", SpacyTrained)]
        except Exception as e:  # spaCy or its model missing
            print(f"(skipping spaCy: {e})")
    return c


def run(train_n=600, test_n=400, include_spacy=True, n_boot=500):
    train = make_docs(train_n, seed=1)
    sets = {"seen names": make_docs(test_n, seed=2), "UNSEEN names": make_docs(test_n, seed=3, held_out=True)}
    rows = []
    for name, make in candidates(include_spacy):
        t0 = time.time()
        model = make().fit(train)
        fit_s = time.time() - t0
        for label, docs in sets.items():
            det = Detector(model, "tagger")
            s = score(det, docs, types=TYPES, n_boot=n_boot)
            bt = score_by_type(det, docs, types=TYPES)
            rows.append((name, label, s, bt, fit_s))
    return rows


def main(argv=None):
    rows = run()
    print(f"{'model':17s} {'test set':13s} {'F1 (95% CI)':26s} {'PERSON F1':>9s} {'ADDRESS F1':>10s} {'fit s':>6s}")
    for name, label, s, bt, fit_s in rows:
        lo, hi = s["ci"]["f1"]
        a = bt["ADDRESS"]["f1"]
        a = "n/a" if a != a else f"{a:.3f}"
        print(f"{name:17s} {label:13s} {s['f1']:.3f} [{lo:.3f}-{hi:.3f}]      {bt['PERSON']['f1']:9.3f} {a:>10s} {fit_s:6.1f}")


if __name__ == "__main__":
    main()
