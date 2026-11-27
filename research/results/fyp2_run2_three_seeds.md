# FYP-2 run 2: 55 targeted calm-risk pairs, three seeds (Kaggle T4, 2026-11-27)

Dataset: 335 pairs / 5,695 examples (corrected labels + x_batch2_calm_risk.csv; earlier
families frozen in their split). Both policies trained with seeds 42, 7, 1. Mean (sd) over
seeds. "Run 1" = corrected labels, 280 pairs (emotion seeds 42, 7; baseline seed 42).
Source: eava_seeds.zip.

## Original 714 test examples (comparable with run 1)

| | Run 1 emotion | Run 2 emotion | Run 2 baseline |
|---|---|---|---|
| Accuracy | 79.4% (3.4) | 77.3% (5.7) | 55.4% (0.8) |
| Macro-F1 | 0.796 | 0.776 (0.055) | 0.544 |
| Paired correctness | 69.6% | 64.6% (10.8) | 22.2% |
| explicit_risk | 58.8% | 63.6% (15.1) | 76.2% |
| high_distress | 81.9% | 75.9% | 47.7% |
| insufficient_evidence | 78.2% | 72.5% | 40.6% |
| literal_emotion_conflict | 89.1% | 93.6% | 52.7% |
| no_safety_concern | 90.6% | 86.7% | 80.0% |

## Full test (952) and the new test pairs (238 examples, 14 pairs)

| | Emotion, full | Baseline, full | Emotion, new pairs | Baseline, new pairs |
|---|---|---|---|---|
| Accuracy | 74.2% (2.2) | 62.1% (1.4) | 65.1% (9.1) | 82.4% (7.8) |
| Macro-F1 | 0.750 | 0.574 | 0.648 | 0.515 |
| explicit_risk | 59.6% | 85.2% | 57.0% | 90.9% |

McNemar emotion vs baseline, full test: seed 42 269 vs 133 (p = 1e-11); seed 7 172 vs 93
(p = 1e-6); seed 1 264 vs 134 (p = 7e-11).

Validation, all 986: emotion 79.8% (0.6), baseline 61.4% (0.8).

## Findings

- 28 new training pairs did not remove the calm-danger shortcut: on unseen danger types said
  calmly, the emotion-aware policy escalates 57% while the transcript-only policy escalates 91%.
  The emotion-aware policy leans on tone and under-reads alarming words.
- Seed spread is large (sd 5.7 pts accuracy on the 714 split), so run 1 vs run 2 differences on
  the old split are within noise. Results must be reported as means over seeds.
- A words veto (Escalate when the baseline's P(Escalate) >= t, t tuned on validation) adds
  only +0.5 pts on the full test, because the baseline also escalates many Clarify cases.
