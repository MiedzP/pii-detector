"""Synthetic documents with seeded PII. Every span is labeled by construction.

Names and street names are split into train and held-out lists, so the learned
tagger can be tested on names it has never seen. Hard negatives (companies,
cities, order numbers, Luhn-invalid card-like numbers, SSN-shaped part numbers,
non-birth dates) are mixed in so the rules make realistic mistakes.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field

FIRST_TRAIN = "James Maria Robert Linda David Susan Daniel Karen Paul Nancy Mark Laura Kevin Emily Brian Anna Jason Rachel Eric Olivia Tyler Grace Adam Nora Sean".split()
FIRST_TEST = "Marcus Priya Hector Yuki Tobias Amara Dmitri Leila Callum Ingrid Rafael Soo-jin Bashir Matilda Anselm Zainab".split()
LAST_TRAIN = "Smith Johnson Garcia Miller Davis Wilson Moore Taylor Clark Lewis Walker Young Allen King Wright Scott Green Baker Adams Nelson Hill Campbell Mitchell Roberts Carter".split()
LAST_TEST = "Okafor Lindqvist Moreau Takahashi Petrov Haddad Delgado Brennan Novak Castellanos Ferreira Whitcombe Adeyemi Kowalski Sandoval Ostrander".split()
STREET_TRAIN = "Maple Oak Cedar Pine Elm Lake Hill Park Washington Lincoln Sunset River Church Willow Spring".split()
STREET_TEST = "Juniper Tamarack Alder Bramble Sycamore Magnolia Hawthorne Larkspur Ironwood Quarry".split()
STREET_TYPE = ["Street", "Avenue", "Road", "Lane", "Boulevard", "Drive", "Court"]
ORGS = ["Northwind Logistics", "Harbor Freight Systems", "Blue Ridge Analytics", "Summit Health Partners", "Cobalt Labs",
        "Redwood Insurance", "Pioneer Supply", "Atlas Dynamics", "Maple Leaf Foods", "Lincoln Financial"]
CITIES = ["Columbus", "Austin", "Boston", "Denver", "Portland", "Raleigh", "Madison", "Phoenix", "Hartford", "Newark"]
EMAIL_DOMAINS = ["example.com", "mail.test", "corp.example.org", "inbox.example.net"]

PII_TYPES = ["PERSON", "ADDRESS", "EMAIL", "PHONE", "SSN", "CREDIT_CARD", "DOB", "MRN"]


@dataclass
class Doc:
    text: str
    spans: list = field(default_factory=list)  # (start, end, type)


def luhn_check(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _luhn_card(rng: random.Random) -> str:
    body = [4] + [rng.randint(0, 9) for _ in range(14)]
    for check in range(10):
        s = "".join(map(str, body + [check]))
        if luhn_check(s):
            return s
    raise AssertionError


def _card_invalid(rng: random.Random) -> str:
    while True:
        s = "".join(str(rng.randint(0, 9)) for _ in range(16))
        if not luhn_check(s):
            return s


class _Builder:
    """Builds a sentence from pieces, recording the char span of each PII piece."""

    def __init__(self):
        self.parts: list[str] = []
        self.spans: list[tuple[int, int, str]] = []
        self.pos = 0

    def t(self, s: str):
        self.parts.append(s)
        self.pos += len(s)

    def e(self, s: str, typ: str):
        self.spans.append((self.pos, self.pos + len(s), typ))
        self.t(s)


class Generator:
    def __init__(self, seed: int, held_out: bool, split: str | None = None):
        self.rng = random.Random(seed)
        self.first = FIRST_TEST if held_out else FIRST_TRAIN
        self.last = LAST_TEST if held_out else LAST_TRAIN
        self.street = STREET_TEST if held_out else STREET_TRAIN
        if split:  # carve a validation slice out of the TRAIN lists; never touches the held-out test lists
            assert split in ("fit", "val") and not held_out
            k = {"fit": slice(None, -5), "val": slice(-5, None)}[split]
            ks = {"fit": slice(None, -3), "val": slice(-3, None)}[split]
            self.first, self.last, self.street = self.first[k], self.last[k], self.street[ks]

    # --- value makers -------------------------------------------------
    def person(self):
        return f"{self.rng.choice(self.first)} {self.rng.choice(self.last)}"

    def address(self):
        r = self.rng
        return f"{r.randint(10, 9899)} {r.choice(self.street)} {r.choice(STREET_TYPE)}"

    def email(self):
        r = self.rng
        local = r.choice([f"{r.choice(self.first)}.{r.choice(self.last)}", f"{r.choice(self.first)[0]}{r.choice(self.last)}", f"user{r.randint(10, 9999)}"]).lower()
        return f"{local}@{r.choice(EMAIL_DOMAINS)}"

    def phone(self):
        r = self.rng
        a, b, c = r.randint(201, 989), r.randint(200, 999), r.randint(0, 9999)
        style = r.random()
        if style < 0.35:
            return f"({a}) {b}-{c:04d}"
        if style < 0.6:
            return f"{a}-{b}-{c:04d}"
        if style < 0.78:
            return f"{a}.{b}.{c:04d}"
        if style < 0.92:
            return f"+1 {a} {b} {c:04d}"
        return f"{a}{b}{c:04d}"  # bare digits: rules are expected to miss most of these

    def ssn(self):
        r = self.rng
        return f"{r.randint(100, 665):03d}-{r.randint(1, 99):02d}-{r.randint(1, 9999):04d}"

    def card(self):
        c = _luhn_card(self.rng)
        return self.rng.choice([c, " ".join(c[i:i + 4] for i in range(0, 16, 4)), "-".join(c[i:i + 4] for i in range(0, 16, 4))])

    def dob(self):
        r = self.rng
        y, m, d = r.randint(1938, 2006), r.randint(1, 12), r.randint(1, 28)
        mon = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][m - 1]
        return r.choice([f"{m:02d}/{d:02d}/{y}", f"{mon} {d}, {y}", f"{y}-{m:02d}-{d:02d}"])

    def mrn(self):
        return f"MRN-{self.rng.randint(100000, 999999)}"

    # --- sentences ----------------------------------------------------
    def sentence(self) -> tuple[str, list]:
        r, b = self.rng, _Builder()
        k = r.randint(0, 17)
        if k == 0:
            b.t("Patient "); b.e(self.person(), "PERSON"); b.t(" ("); b.e(self.mrn(), "MRN"); b.t(") called from "); b.e(self.phone(), "PHONE"); b.t(".")
        elif k == 1:
            b.e(self.person(), "PERSON"); b.t(" lives at "); b.e(self.address(), "ADDRESS"); b.t(f", {r.choice(CITIES)}.")
        elif k == 2:
            b.t("Please send the invoice to "); b.e(self.email(), "EMAIL"); b.t(".")
        elif k == 3:
            b.t("Thanks, "); b.e(self.person(), "PERSON"); b.t(".")
        elif k == 4:
            b.t("Dr. "); b.e(self.person(), "PERSON"); b.t(" reviewed the chart; DOB: "); b.e(self.dob(), "DOB"); b.t(".")
        elif k == 5:
            b.t("SSN on file is "); b.e(self.ssn(), "SSN"); b.t(" for "); b.e(self.person(), "PERSON"); b.t(".")
        elif k == 6:
            b.t("The card "); b.e(self.card(), "CREDIT_CARD"); b.t(" was declined for "); b.e(self.person(), "PERSON"); b.t(".")
        elif k == 7:
            b.t("Ship to "); b.e(self.address(), "ADDRESS"); b.t(f" in {r.choice(CITIES)}; call "); b.e(self.phone(), "PHONE"); b.t(" on arrival.")
        elif k == 8:
            b.t("Ms. "); b.e(self.person(), "PERSON"); b.t(" was born on "); b.e(self.dob(), "DOB"); b.t(" and prefers email at "); b.e(self.email(), "EMAIL"); b.t(".")
        # --- hard negatives: no PII, but look like it -------------------
        elif k == 9:
            b.t(f"{r.choice(ORGS)} confirmed order {r.randint(10**7, 10**8 - 1)} shipped from {r.choice(CITIES)}.")
        elif k == 10:
            b.t(f"Ref {_card_invalid(r)} was logged by {r.choice(ORGS)}.")
        elif k == 11:
            b.t(f"Part number {r.randint(100, 999)}-{r.randint(10, 99)}-{r.randint(1000, 9999)} is back in stock at {r.choice(CITIES)}.")
        elif k == 12:
            b.t(f"The invoice is dated {r.randint(1, 12):02d}/{r.randint(1, 28):02d}/{r.randint(2024, 2026)} and due in 30 days.")
        elif k == 13:
            b.t(f"{r.choice(ORGS)} opened an office on {r.choice(self.street)} Street Plaza last spring.")  # org-ish street words, not an address
        # --- more PII mixes -------------------------------------------
        elif k == 14:
            b.t("Contact "); b.e(self.person(), "PERSON"); b.t(" at "); b.e(self.phone(), "PHONE"); b.t(" or "); b.e(self.email(), "EMAIL"); b.t(".")
        elif k == 15:
            b.t(f"{r.choice(ORGS)} hired "); b.e(self.person(), "PERSON"); b.t(f" in {r.choice(CITIES)}.")
        elif k == 16:
            b.t("Mailing address: "); b.e(self.address(), "ADDRESS"); b.t(".")
        else:
            b.t("Record "); b.e(self.mrn(), "MRN"); b.t(" lists DOB "); b.e(self.dob(), "DOB"); b.t(".")
        return "".join(b.parts), b.spans

    def doc(self) -> Doc:
        text, spans = "", []
        for _ in range(self.rng.randint(3, 5)):
            s, sp = self.sentence()
            off = len(text) + (1 if text else 0)
            text = f"{text} {s}" if text else s
            spans += [(a + off, z + off, t) for a, z, t in sp]
        return Doc(text, spans)


def make_docs(n: int, seed: int, held_out: bool = False, split: str | None = None) -> list[Doc]:
    g = Generator(seed, held_out, split)
    return [g.doc() for _ in range(n)]
