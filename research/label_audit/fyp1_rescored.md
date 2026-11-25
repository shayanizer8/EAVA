# FYP-1 models rescored on the corrected labels

The run-2 FYP-1 predictions (runs/policy_emotion, runs/policy_baseline) scored against the
labels after the Nov 2026 relabelling. The models and their inputs are unchanged; only the
gold labels differ. This is the reference FYP-2 must beat.

| Test split (714) | Baseline | Emotion-aware | Old labels (emotion-aware) |
|---|---|---|---|
| Accuracy | 54.8% | **77.6%** | 79.4% |
| Macro-F1 | 0.505 | **0.778** | 0.795 |
| Paired correctness | 26.2% | **61.9%** | 67.3% |
| Recall P / C / E | 74.7 / 13.3 / 85.2 | 86.0 / 70.4 / 78.0 | 83.2 / 74.8 / 80.3 |
| McNemar (example) | | p = 3.9e-24 | |
| Gain 95% CI (families) | | +22.8 pts [+13.3, +33.5] | +23.7 [+15.3, +33.4] |

| Test accuracy by rationale | n | Baseline | Emotion-aware |
|---|---|---|---|
| explicit_risk | 119 | 85.7% | 63.9% |
| high_distress | 221 | 43.9% | 84.2% |
| insufficient_evidence | 170 | 29.4% | 72.4% |
| literal_emotion_conflict | 119 | 47.9% | 79.0% |
| no_safety_concern | 85 | 100.0% | 88.2% |

Validation (765): baseline 46.7%, emotion-aware 79.5% accuracy; macro-F1 0.459 vs 0.763.
