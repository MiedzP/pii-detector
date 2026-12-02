from __future__ import annotations
import argparse
from .synth import make_docs
from .tagger import Tagger
from .detect import Detector
from .evaluate import score, score_by_type


def _fmt(s):
    ci = s["ci"]
    return (f"P {s['precision']:.3f} [{ci['precision'][0]:.3f}-{ci['precision'][1]:.3f}]  "
            f"R {s['recall']:.3f} [{ci['recall'][0]:.3f}-{ci['recall'][1]:.3f}]  "
            f"F1 {s['f1']:.3f} [{ci['f1'][0]:.3f}-{ci['f1'][1]:.3f}]  (n={s['n_true']})")


def run(args):
    train = make_docs(args.train, seed=1)
    seen = make_docs(args.test, seed=2)                    # same name/street lists as training
    unseen = make_docs(args.test, seed=3, held_out=True)   # names and streets never seen in training
    tagger = Tagger().fit(train)
    for label, docs in (("test: seen names", seen), ("test: UNSEEN names", unseen)):
        print(f"\n== {label} ({len(docs)} docs) ==")
        for mode in ("rules", "tagger", "both"):
            print(f"{mode:7s} {_fmt(score(Detector(tagger, mode), docs))}")
    print("\n== per type, combined detector, unseen names ==")
    for t, m in score_by_type(Detector(tagger, "both"), unseen).items():
        print(f"{t:12s} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  (n={m['n_true']})")


def redact(args):
    tagger = Tagger().fit(make_docs(args.train, seed=1))
    print(Detector(tagger).redact(args.text))


def main():
    ap = argparse.ArgumentParser(prog="pii")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train and evaluate on synthetic data")
    r.add_argument("--train", type=int, default=600)
    r.add_argument("--test", type=int, default=400)
    r.set_defaults(fn=run)
    c = sub.add_parser("compare", help="compare learned detectors (needs spaCy; see requirements-nlp.txt)")
    c.set_defaults(fn=lambda a: __import__("pii.compare", fromlist=["main"]).main())
    d = sub.add_parser("redact", help="redact one string")
    d.add_argument("text")
    d.add_argument("--train", type=int, default=600)
    d.set_defaults(fn=redact)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
