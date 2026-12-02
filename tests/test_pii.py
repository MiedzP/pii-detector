import pytest
from pii.synth import make_docs, luhn_check, FIRST_TRAIN, FIRST_TEST, LAST_TRAIN, LAST_TEST
from pii.rules import detect_rules
from pii.tagger import Tagger
from pii.detect import Detector
from pii.evaluate import score


@pytest.fixture(scope="module")
def tagger():
    return Tagger().fit(make_docs(300, seed=1))


def types(text):
    return {(text[a:z], t) for a, z, t in detect_rules(text)}


def test_spans_match_text_and_do_not_overlap():
    for d in make_docs(50, seed=5):
        spans = sorted(d.spans)
        for (a, z, _), nxt in zip(spans, spans[1:] + [(len(d.text), 0, "")]):
            assert 0 <= a < z <= len(d.text) and z <= nxt[0]


def test_generation_is_seeded():
    assert [d.text for d in make_docs(5, 9)] == [d.text for d in make_docs(5, 9)]


def test_name_lists_are_disjoint():
    assert not set(FIRST_TRAIN) & set(FIRST_TEST) and not set(LAST_TRAIN) & set(LAST_TEST)


def test_luhn():
    assert luhn_check("4111111111111111") and not luhn_check("4111111111111112")


def test_card_requires_luhn():
    assert ("4111 1111 1111 1111", "CREDIT_CARD") in types("Card 4111 1111 1111 1111.")
    assert not any(t == "CREDIT_CARD" for _, t in types("Ref 4111 1111 1111 1112."))


def test_ssn_validity_rules():
    assert ("123-45-6789", "SSN") in types("SSN 123-45-6789")
    assert not types("SSN 000-12-3456") and not types("SSN 666-12-3456") and not types("SSN 912-12-3456")


def test_phone_formats():
    for p in ["(212) 555-0147", "212-555-0147", "212.555.0147", "+1 212 555 0147"]:
        assert (p, "PHONE") in types(f"Call {p} now")


def test_dob_needs_birth_cue():
    assert ("03/14/1985", "DOB") in types("Born on 03/14/1985.")
    assert not types("The invoice is dated 03/14/2025.")


def test_email_and_mrn():
    assert {("a.b@example.com", "EMAIL"), ("MRN-123456", "MRN")} <= types("a.b@example.com MRN-123456")


def test_known_false_positive_ssn_shaped_part_number():
    # documented limitation: rules cannot tell a part number from an SSN
    assert ("123-45-6789", "SSN") in types("Part number 123-45-6789 is in stock")


def test_redact(tagger):
    out = Detector(tagger).redact("Please send the invoice to jo@example.com. Call (212) 555-0147.")
    assert "jo@example.com" not in out and "555-0147" not in out and "[EMAIL]" in out and "[PHONE]" in out


def test_combined_beats_either_alone_on_unseen_names(tagger):
    docs = make_docs(150, seed=3, held_out=True)
    f = {m: score(Detector(tagger, m), docs, n_boot=50)["f1"] for m in ("rules", "tagger", "both")}
    assert f["both"] > f["rules"] and f["both"] > f["tagger"]


def test_tagger_finds_unseen_names(tagger):
    docs = make_docs(150, seed=3, held_out=True)
    s = score(Detector(tagger, "tagger"), docs, types=["PERSON"], n_boot=50)
    assert s["recall"] > 0.8


def test_mlp_tagger_trains_and_predicts():
    t = Tagger("mlp", hidden=8).fit(make_docs(60, seed=1))
    assert isinstance(t.predict("Thanks, James Smith."), list)


def test_spacy_trained_smoke():
    pytest.importorskip("spacy")
    from pii.spacy_ner import SpacyTrained
    m = SpacyTrained(epochs=1).fit(make_docs(30, seed=1))
    assert isinstance(m.predict("Thanks, James Smith."), list)
