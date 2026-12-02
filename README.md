# pii-detector

Detects personal data in free text with two parts: regex rules with validators (Luhn, SSN rules, birth-date cues) for structured types, and a small learned tagger for names and street addresses. Evaluated with entity-level precision and recall and bootstrap confidence intervals. Ships with tests, a Dockerfile and a GitHub Actions workflow.

**Everything here runs on synthetic text.** No real people, no real records. Read "What this does not show" before quoting any number.

```
python -m pii run                  # train + evaluate (about 10 seconds)
python -m pii redact "text ..."    # redact one string
python -m pii compare              # logreg vs MLP vs spaCy (pip install -r requirements-nlp.txt)
pytest -q                          # 15 tests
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

## Which learned model? (PERSON + ADDRESS only)

Same training docs (600) and same test sets for every row. Scoring is exact span plus type, with bootstrap CIs. One run, one seed.

| Model | Seen-names F1 | **Unseen-names F1** (95% CI) | PERSON F1 (unseen) | Fit time |
|---|---|---|---|---|
| Logistic regression (default) | 1.000 | **0.957** (0.945-0.968) | 0.944 | 1 s |
| MLP, 16 hidden neurons | 1.000 | 0.799 (0.774-0.822) | 0.746 | 5 s |
| MLP, 64 hidden neurons | 1.000 | 0.810 (0.786-0.833) | 0.757 | 14 s |
| MLP, 256 hidden neurons | 1.000 | 0.893 (0.874-0.911) | 0.868 | 58 s |
| spaCy `en_core_web_sm`, pretrained | 0.776 | 0.680 (0.652-0.705) | 0.781 | no training |
| spaCy blank pipeline, trained on the same docs | 1.000 | 0.907 (0.892-0.921) | 0.887 | 26 s |

Activation sweep (`python scripts/activation_sweep.py`), unseen-names F1 on PERSON + ADDRESS:

| Hidden neurons | ReLU | Sigmoid | Tanh |
|---|---|---|---|
| 16 | 0.799 | 0.877 | 0.767 |
| 64 | 0.810 | 0.894 | 0.848 |
| 256 | 0.893 | 0.836 | 0.869 |

Sigmoid helped the small networks and hurt the 256-neuron one. None beats logistic regression (0.957). One training seed per cell; the CIs only capture test-set sampling, not training randomness, so treat gaps under about 0.03 as noise.

What the table says:

- **More neurons helped, up to a point.** MLP PERSON F1 on unseen names went 0.746, 0.757, 0.868 for 16, 64, 256 neurons. All three score 1.000 on seen names, so the small networks memorize the training names.
- **The simple linear model won on the single-seed run.** With 5 seeds and early stopping on validation names, a ReLU MLP ties it (see below). With 600 documents, extra capacity mostly adds memorization unless something stops it.
- **Pretrained spaCy has no ADDRESS label**, so its overall F1 is capped. Compare it on PERSON: 0.911 on seen names, 0.781 on unseen. Even a pretrained model does worse on rarer names.
- **Untuned.** The MLPs use default settings with scikit-learn's early stopping on a validation split of seen names, which may favor memorization. A tuned MLP or a transformer could do better. This shows the baselines, not a ceiling.

### ReLU, tuned (5 seeds, 256 hidden neurons)

`python scripts/relu_tuning.py CONFIG`. Each seed changes the training documents and the network initialization. Test set is the same held-out-names set for every run. "Early stopping" picks the best epoch on validation names carved out of the training lists, never the test names.

| Setup | Unseen-names F1 (mean, sd) | PERSON F1 (mean) |
|---|---|---|
| Logistic regression | 0.908 (0.016) | 0.879 |
| ReLU MLP, default | 0.844 (0.014) | 0.808 |
| ReLU MLP, L2 alpha 0.01 | 0.832 (0.014) | 0.792 |
| ReLU MLP, L2 alpha 0.1 | 0.758 (0.012) | 0.695 |
| **ReLU MLP, early stopping on validation names** | **0.922** (0.016) | **0.902** |
| ReLU MLP, early stopping + alpha 0.01 | 0.784 (0.042) | 0.722 |

- **Early stopping on held-out names fixed most of the memorization.** It lifted ReLU from 0.844 to 0.922 and ties the logistic regression (0.908). The 0.014 gap is about one standard deviation with 5 seeds, so call it a tie.
- **L2 regularization alone hurt.** Stronger alpha lowered F1 each time.
- **The earlier logistic-regression number (0.957) was a lucky seed.** Across 5 training sets it averages 0.908. Treat single-seed numbers in the tables above as optimistic.
- The early-stopped MLP trained on fewer names (20 first, 20 last, 12 streets) because the rest were reserved for validation, and it still matched the baseline.

## What this does not show

- **Templates are easy.** ADDRESS and DOB hit 1.000 because the synthetic sentences are regular. Do not read that as real-world accuracy. Ad-hoc text can miss: `python -m pii redact "... lives at 88 Juniper Lane, call ..."` tags `88 Juniper` and leaves `Lane` out.
- **No real text.** Real names, typos, other languages and messy formats are not covered.
- **Numbers depend on the generator.** Change the hard-negative mix and the precision and recall change.
- **Not a compliance tool.** Do not use it to redact real PHI/PII.
- **Docker and CI:** the image build and workflow are written but were not run in the authoring sandbox (no Docker daemon there). The workflow's first run is the first real test of both.

## Next

- Try a transformer NER and tune the MLP (regularization, early stopping on held-out names).
- Evaluate on a public de-identification corpus with real labels.
- Add a regression test that pins the combined F1 range.
