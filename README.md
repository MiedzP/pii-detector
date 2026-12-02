# pii-detector

Detects personal data in free text with two parts: regex rules with validators (Luhn, SSN rules, birth-date cues) for structured types, and a small learned tagger for names and street addresses. Evaluated with entity-level precision and recall and bootstrap confidence intervals. Ships with tests, a Dockerfile and a GitHub Actions workflow.

**Everything here runs on synthetic text.** No real people, no real records. Read "What this does not show" before quoting any number.

```
python -m pii run                  # train + evaluate (about 10 seconds)
python -m pii redact "text ..."    # redact one string
pytest -q                          # 13 tests
docker build -t pii-detector . && docker run --rm pii-detector run
```

## Design

| Type | Method | Why |
|---|---|---|
| EMAIL, PHONE, SSN, CREDIT_CARD, MRN | Regex + validators | Structured, so rules are exact and explainable. Cards must pass Luhn; SSNs must be plausible. |
| DOB | Regex, needs a birth cue ("born on", "DOB:") | A bare date is not personal data. |
| PERSON, ADDRESS | Logistic regression over token features (shape, neighbors, suffix) | Names cannot be listed. No gazetteer, so it has to learn context. |

Rule spans win overlaps. The tagger is a simple baseline, not a neural network.

## Evaluation setup

- Documents come from a seeded generator, so every span is labeled by construction.
- Names and street names are split into **training lists and held-out lists**. The "UNSEEN names" test uses only held-out values, so the tagger cannot memorize them.
- Hard negatives are mixed in: companies, cities, 8-digit order numbers, Luhn-invalid 16-digit numbers, SSN-shaped part numbers, non-birth dates, and 8% of phone numbers written as bare digits.
- Scoring is exact span plus type. 95% intervals come from resampling documents 1,000 times. Default run: 600 training docs, 400 test docs per set.

## Results (default run, seed-fixed)

UNSEEN names, 2,201 true entities:

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| rules only | 0.922 | 0.520 | 0.665 |
| tagger only | 0.960 | 0.449 | 0.612 |
| **both** | **0.939** (0.929-0.948) | **0.970** (0.963-0.976) | **0.954** (0.947-0.961) |

Per type (combined, unseen names): PERSON F1 0.944, PHONE recall 0.930, SSN precision 0.505. Everything else is 1.000.

Two readings worth keeping:

- **The two parts need each other.** Neither alone passes F1 0.67; together 0.954. The combined result beats both in a test.
- **SSN precision is 0.505, and that is the real finding.** SSN-shaped part numbers (`123-45-6789`) match the rule and no validator can tell them apart. A real system needs context cues or a downstream check. A test pins this limitation.

## What this does not show

- **Templates are easy.** ADDRESS and DOB hit 1.000 because the synthetic sentences are regular. Do not read that as real-world accuracy. Ad-hoc text can miss: `python -m pii redact "... lives at 88 Juniper Lane, call ..."` tags `88 Juniper` and leaves `Lane` out.
- **No real text.** Real names, typos, other languages and messy formats are not covered.
- **Numbers depend on the generator.** Change the hard-negative mix and the precision and recall change.
- **Not a compliance tool.** Do not use it to redact real PHI/PII.
- **Docker and CI:** the image build and workflow are written but were not run in the authoring sandbox (no Docker daemon there). The workflow's first run is the first real test of both.

## Next

- Add a spaCy or transformer NER as a third detector and compare on the same sets.
- Evaluate on a public de-identification corpus with real labels.
- Add a regression test that pins the combined F1 range.
