# FYP-2 run 3: emotion dropout, three seeds (Kaggle T4, 2026-11-27)

Emotion-aware policy with emotion_dropout 0.3 (configs/policy_emotion_dropout.yaml), same
335-pair dataset and seeds (42, 7, 1) as run 2; compared with run 2's emotion-aware policy
and baseline. Mean (sd) over seeds. Source: eava_dropout.zip.

| Test | Run 3 dropout | Run 2 emotion | Baseline |
|---|---|---|---|
| Original 714: accuracy | 77.8% (4.2) | 77.3% (5.7) | 55.4% |
| Original 714: paired | 67.6% (6.4) | 64.6% (10.8) | 22.2% |
| Full 952: accuracy | 73.4% (4.7) | 74.2% (2.2) | 62.1% |
| Full 952: explicit_risk | 52.6% | 59.6% | 85.2% |
| New pairs: explicit_risk | 50.6% | 57.0% | 90.9% |
| Validation 986: accuracy | 81.5% (2.1) | 79.8% (0.6) | 61.4% |

Dropout vs baseline, full test McNemar: p = 0.004, 6e-8, 9e-16 (seeds 42, 7, 1).
Dropout vs run 2: seed 42 worse (60 vs 139, p = 2e-8), seed 7 better (130 vs 96, p = 0.03),
seed 1 no difference (p = 0.08).

## Diagnosis: test explicit_risk accuracy by emotion condition

| | Calm reading | Emotional reading | Emotion unavailable |
|---|---|---|---|
| Run 2 emotion (s42/s7/s1) | 26 / 68 / 17% | 88 / 83 / 83% | 22 / 39 / 17% |
| Run 3 dropout | 33 / 28 / 37% | 56 / 82 / 88% | 33 / 17 / 28% |
| Baseline (words only) | 83 / 94 / 78% | same | same |

With no emotion reading, the emotion-aware policy still fails to escalate dangerous words
(17-39%) that the words-only policy escalates (78-94%). Cause: unavailable-emotion examples
are labelled with the fallback action, which is Clarify for every tone-driven pair (the
majority), so "emotion unavailable" itself became a Clarify cue; dropout adds more such
examples and does not teach word reading.

## Combining the two policies (offline, from saved probabilities)

- Words veto (run 2): +0.5 pts full-test accuracy.
- Logistic-regression stacker on both policies' log-probabilities, fitted on validation:
  run 2 74.2% -> 73.8%; run 3 73.4% -> 74.2% (explicit_risk 52.6% -> 62.1%, other codes down).
  Validation does not show the weakness (new validation families: explicit_risk 86%), so
  nothing learned there transfers to the four new test families.

## Conclusion

Three interventions (targeted data, emotion dropout, policy combination) left the test
explicit_risk gap and overall accuracy within seed noise. Run 2's configuration (no dropout)
stays the reference model.
