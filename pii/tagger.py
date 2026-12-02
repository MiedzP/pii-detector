"""A small learned tagger for PERSON and ADDRESS: logistic regression over token features.

Not a neural NER. It is a deliberately simple baseline: word shape, neighbors and
suffix features, no gazetteer, so it has to learn context rather than memorize names.
"""
from __future__ import annotations
import re
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

_TOK = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")
TAGGED = ("PERSON", "ADDRESS")


def tokenize(text: str):
    return [(m.group(), m.start(), m.end()) for m in _TOK.finditer(text)]


def _shape(w: str) -> str:
    s = re.sub(r"[A-Z]", "A", w)
    s = re.sub(r"[a-z]", "a", s)
    return re.sub(r"\d", "0", s)


def _feats(toks, i):
    w = toks[i][0]
    f = {"bias": 1, "shape": _shape(w), "cap": w[:1].isupper(), "digit": w.isdigit(), "len": min(len(w), 12),
         "suf2": w[-2:].lower(), "suf3": w[-3:].lower(), "street_type": w in ("Street", "Avenue", "Road", "Lane", "Boulevard", "Drive", "Court")}
    for d in (-2, -1, 1, 2):
        j = i + d
        o = toks[j][0] if 0 <= j < len(toks) else "<pad>"
        f[f"w{d}"] = o.lower()
        f[f"shape{d}"] = _shape(o) if o != "<pad>" else o
        f[f"cap{d}"] = o[:1].isupper()
    f["sent_start"] = i == 0 or toks[i - 1][0] in ".;"
    return f


def _labels(toks, spans):
    out = []
    for _, a, z in toks:
        lab = "O"
        for s, e, t in spans:
            if t in TAGGED and a < e and z > s:
                lab = t
        out.append(lab)
    return out


class Tagger:
    def __init__(self, model: str = "logreg", hidden: int = 64, seed: int = 0, activation: str = "relu"):
        """model: 'logreg' (default) or 'mlp' (one hidden layer of `hidden` neurons)."""
        assert model in ("logreg", "mlp")
        self.vec = DictVectorizer()
        self.clf = (LogisticRegression(max_iter=300, C=3.0) if model == "logreg"
                    else MLPClassifier(hidden_layer_sizes=(hidden,), activation=activation, max_iter=80, early_stopping=True, random_state=seed))

    def fit(self, docs):
        X, y = [], []
        for d in docs:
            toks = tokenize(d.text)
            X += [_feats(toks, i) for i in range(len(toks))]
            y += _labels(toks, d.spans)
        self.clf.fit(self.vec.fit_transform(X), y)
        return self

    def predict(self, text: str):
        toks = tokenize(text)
        if not toks:
            return []
        labs = self.clf.predict(self.vec.transform([_feats(toks, i) for i in range(len(toks))]))
        spans, cur = [], None
        for (w, a, z), lab in zip(toks, labs):
            if lab == "O":
                cur = None
                continue
            if cur and cur[2] == lab and a - cur[1] <= 1:
                cur[1] = z
            else:
                cur = [a, z, lab]
                spans.append(cur)
        return [tuple(s) for s in spans]
