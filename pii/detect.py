from __future__ import annotations
from .rules import detect_rules, resolve
from .tagger import Tagger


class Detector:
    """mode: 'rules', 'tagger' or 'both'. In 'both', rule spans win overlaps."""

    def __init__(self, tagger: Tagger | None = None, mode: str = "both"):
        assert mode in ("rules", "tagger", "both")
        self.tagger, self.mode = tagger, mode

    def detect(self, text: str):
        spans = []
        if self.mode in ("rules", "both"):
            spans += detect_rules(text)
        if self.mode in ("tagger", "both") and self.tagger is not None:
            tag = self.tagger.predict(text)
            rule = spans if self.mode == "both" else []
            spans += [s for s in tag if all(s[1] <= r[0] or s[0] >= r[1] for r in rule)]
        return resolve(spans)

    def redact(self, text: str) -> str:
        out, last = [], 0
        for a, z, t in self.detect(text):
            out += [text[last:a], f"[{t}]"]
            last = z
        out.append(text[last:])
        return "".join(out)
