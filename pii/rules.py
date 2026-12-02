"""Regex rules with validators. Rules own the structured types; the tagger owns names and addresses."""
from __future__ import annotations
import re
from .synth import luhn_check

_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("MRN", re.compile(r"\bMRN-\d{6}\b")),
    ("CREDIT_CARD", re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}\b")),
]
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = rf"(?:\d{{1,2}}/\d{{1,2}}/\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}|(?:{_MONTHS}) \d{{1,2}}, \d{{4}})"
# a date counts as a birth date only when a birth cue sits right before it
_DOB = re.compile(rf"(?i:born on|dob:?|birth date:?|date of birth:?)\s+(?P<d>{_DATE})")


def _valid(typ: str, s: str) -> bool:
    if typ == "CREDIT_CARD":
        return luhn_check(re.sub(r"\D", "", s))
    if typ == "SSN":
        a, g, _ = s.split("-")
        return a not in ("000", "666") and not a.startswith("9") and g != "00"
    return True


def detect_rules(text: str) -> list[tuple[int, int, str]]:
    out = []
    for typ, pat in _PATTERNS:
        for m in pat.finditer(text):
            if _valid(typ, m.group()):
                out.append((m.start(), m.end(), typ))
    for m in _DOB.finditer(text):
        out.append((m.start("d"), m.end("d"), "DOB"))
    return resolve(out)


def resolve(spans):
    """Drop spans that overlap an earlier-kept one (longer first, then earlier)."""
    kept = []
    for s in sorted(spans, key=lambda x: (-(x[1] - x[0]), x[0])):
        if all(s[1] <= k[0] or s[0] >= k[1] for k in kept):
            kept.append(s)
    return sorted(kept)
