"""ReLU MLP (256 hidden) with regularization and validation-based early stopping, over seeds.

usage: python scripts/relu_tuning.py CONFIG   (CONFIG: logreg | base | alpha01 | alpha1 | early | early_alpha)
Prints one JSON line per seed. Seed varies the training data and the network init.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pii.synth import make_docs
from pii.tagger import Tagger
from pii.detect import Detector
from pii.evaluate import score, score_by_type

cfg = sys.argv[1]
T = ["PERSON", "ADDRESS"]
test = make_docs(400, seed=3, held_out=True)
for s in range(5):
    if cfg == "logreg":
        m = Tagger("logreg").fit(make_docs(600, seed=10 + s))
    elif cfg == "base":
        m = Tagger("mlp", hidden=256, seed=s).fit(make_docs(600, seed=10 + s))
    elif cfg == "alpha01":
        m = Tagger("mlp", hidden=256, seed=s, alpha=1e-2).fit(make_docs(600, seed=10 + s))
    elif cfg == "alpha1":
        m = Tagger("mlp", hidden=256, seed=s, alpha=1e-1).fit(make_docs(600, seed=10 + s))
    elif cfg in ("early", "early_alpha"):
        a = 1e-2 if cfg == "early_alpha" else 1e-4
        m = Tagger("mlp", hidden=256, seed=s, alpha=a, early_stopping=False).fit_early(
            make_docs(600, seed=10 + s, split="fit"), make_docs(200, seed=50 + s, split="val"))
    d = Detector(m, "tagger")
    r = score(d, test, types=T, n_boot=100)
    print(json.dumps({"cfg": cfg, "seed": s, "f1": r["f1"], "person_f1": score_by_type(d, test, types=["PERSON"])["PERSON"]["f1"]}), flush=True)
