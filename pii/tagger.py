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
    def __init__(self, model: str = "logreg", hidden: int = 64, seed: int = 0, activation: str = "relu", alpha: float = 1e-4, early_stopping: bool = True):
        """model: 'logreg' (default) or 'mlp' (one hidden layer of `hidden` neurons)."""
        assert model in ("logreg", "mlp")
        self.vec = DictVectorizer()
        self.clf = (LogisticRegression(max_iter=300, C=3.0) if model == "logreg"
                    else MLPClassifier(hidden_layer_sizes=(hidden,), activation=activation, alpha=alpha, max_iter=80, early_stopping=early_stopping, random_state=seed))

    # Labels are encoded as ints: some scikit-learn versions fail on string labels with MLP early stopping.
    _CLASSES = ["O", "PERSON", "ADDRESS"]

    def _enc(self, y):
        return [self._CLASSES.index(v) for v in y]

    def fit(self, docs):
        X, y = [], []
        for d in docs:
            toks = tokenize(d.text)
            X += [_feats(toks, i) for i in range(len(toks))]
            y += _labels(toks, d.spans)
        self.clf.fit(self.vec.fit_transform(X), self._enc(y))
        return self

    def fit_early(self, docs, val_docs, max_epochs: int = 40, patience: int = 5):
        """MLP only. Train epoch by epoch; keep the epoch with the best token F1 on val_docs.

        val_docs should use names the model has not trained on, so early stopping rewards
        generalization instead of memorization."""
        import copy
        import numpy as np
        from sklearn.metrics import f1_score
        def xy(ds):
            X, y = [], []
            for d in ds:
                toks = tokenize(d.text)
                X += [_feats(toks, i) for i in range(len(toks))]
                y += _labels(toks, d.spans)
            return X, y
        X, y = xy(docs)
        Xv, yv = xy(val_docs)
        Xs = self.vec.fit_transform(X)
        Xvs = self.vec.transform(Xv)
        y, yv = self._enc(y), self._enc(yv)
        classes = np.arange(len(self._CLASSES))
        best, best_clf, bad = -1.0, None, 0
        for _ in range(max_epochs):
            self.clf.partial_fit(Xs, y, classes=classes)
            f = f1_score(yv, self.clf.predict(Xvs), labels=[c for c in classes if c != 0], average="micro")
            if f > best:
                best, best_clf, bad = f, copy.deepcopy(self.clf), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        self.clf = best_clf
        return self

    def predict(self, text: str):
        toks = tokenize(text)
        if not toks:
            return []
        labs = [self._CLASSES[k] for k in self.clf.predict(self.vec.transform([_feats(toks, i) for i in range(len(toks))]))]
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
