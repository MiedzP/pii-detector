"""spaCy NER detectors (optional dependency: pip install -r requirements-nlp.txt).

SpacyPretrained: off-the-shelf en_core_web_sm. It knows PERSON but has no ADDRESS label.
SpacyTrained: a blank English pipeline (tok2vec + NER, a small neural network) trained
on the same synthetic training docs as the other taggers.
"""
from __future__ import annotations
import random
import spacy
from spacy.training import Example

LABELS = ("PERSON", "ADDRESS")


class SpacyPretrained:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer", "attribute_ruler"])

    def fit(self, docs):
        return self  # nothing to train

    def predict(self, text: str):
        return [(e.start_char, e.end_char, "PERSON") for e in self.nlp(text).ents if e.label_ == "PERSON"]


class SpacyTrained:
    def __init__(self, epochs: int = 12, seed: int = 0):
        self.epochs, self.seed = epochs, seed
        self.nlp = spacy.blank("en")
        ner = self.nlp.add_pipe("ner")
        for lab in LABELS:
            ner.add_label(lab)

    def fit(self, docs):
        spacy.util.fix_random_seed(self.seed)
        examples = []
        for d in docs:
            doc = self.nlp.make_doc(d.text)
            ents = [(a, z, t) for a, z, t in d.spans if t in LABELS and doc.char_span(a, z, alignment_mode="strict")]
            examples.append(Example.from_dict(doc, {"entities": ents}))
        opt = self.nlp.initialize(lambda: examples)
        rng = random.Random(self.seed)
        for _ in range(self.epochs):
            rng.shuffle(examples)
            for batch in spacy.util.minibatch(examples, size=16):
                self.nlp.update(batch, drop=0.2, sgd=opt)
        return self

    def predict(self, text: str):
        return [(e.start_char, e.end_char, e.label_) for e in self.nlp(text).ents]
