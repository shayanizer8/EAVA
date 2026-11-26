# FYP-2 run 1: corrected labels and learning curve (Kaggle T4, 2026-11-26)

Dataset: 280 pairs / 4,760 examples after the label audit (65 pairs relabelled). Emotion-aware
policy trained on 25/50/75/100% of training families with seeds 42 and 7; baseline retrained
once (seed 42). Source: eava_learning_curve.zip.

## Learning curve (test split, 714 examples, mean of two seeds)

| Train share | Families | Test acc (min-max) | Test macro-F1 | Val macro-F1 |
|---|---|---|---|---|
| 25% | 15 | 68.1% (67.2-68.9) | 0.680 | 0.714 |
| 50% | 29 | 74.1% (72.0-76.2) | 0.746 | 0.764 |
| 75% | 43 | 79.6% (78.4-80.7) | 0.795 | 0.788 |
| 100% | 57 | 79.4% (77.0-81.8) | 0.796 | 0.819 |

## Emotion-aware (100%, seed 42) vs baseline on corrected labels

| | Baseline | Emotion-aware | FYP-1 model rescored |
|---|---|---|---|
| Test accuracy | 56.2% | 77.0% (seed 7: 81.8%) | 77.6% |
| Test macro-F1 | 0.545 | 0.773 (seed 7: 0.819) | 0.778 |
| Test paired correctness | 23.8% | 67.6% | 61.9% |
| Validation accuracy | 54.4% | 85.9% | 79.5% |
| McNemar (example), test | | 218 vs 69, p = 3.6e-19 | |
| Pair-level McNemar, test | | 40 vs 9, p = 9.3e-6 | |
| Gain, 95% CI over 12 families | | +20.9 pts [+10.8, +32.1] | |

Test accuracy by rationale (seed 42): explicit_risk 60.5% (baseline 85.7%), high_distress
77.8% (47.5%), insufficient_evidence 77.6% (37.1%), literal_emotion_conflict 81.5% (52.9%),
no_safety_concern 90.6% (80.0%).

explicit_risk errors: 47 of 119 examples, every one an Escalate case answered Clarify (37)
or Proceed (10); 32 of the 47 are calm versions. The test split holds only 7 explicit_risk
pairs, and 4 of them (SH024, SL027, SX007, WH034) account for all the errors.
