# Audio evaluation rescored on the corrected labels

The FYP-1 run-2 models' decisions on the 84 paired Gemini-TTS clips (runs/audio_eval, T4 GPU;
runs/audio_eval_cpu, laptop CPU) scored against the labels after the label audit. Decisions
are unchanged; 12 of the 84 gold labels changed (12 of 42 pairs touched).

| T4 GPU (84 clips) | Baseline | Emotion-aware | Emotion-aware, oracle transcript |
|---|---|---|---|
| Accuracy | 54.8% | **71.4%** (was 72.6%) | 70.2% |
| Macro-F1 | 0.502 | 0.719 | 0.707 |
| Both clips of a pair correct | 10/42 | 20/42 | 19/42 |
| Recall P / C / E | 70.4 / 13.3 / 85.2 | 77.8 / 56.7 / 81.5 | 74.1 / 56.7 / 81.5 |
| McNemar emotion vs baseline | | 20 vs 6, p = 0.009 | |

Laptop CPU: emotion-aware 71.4% (was 75.0%), baseline 54.8%; McNemar 19 vs 5, p = 0.007.

The FYP-2 retrained models have not yet been run on audio (their adapters were not kept).

## FYP-2 run 2, seed 42 (the live model from 2026-11-27)

Laptop CPU, Whisper small.en, corrected labels (runs/fyp2_run2_s42/audio_eval):

| 84 clips | Baseline | Emotion-aware | FYP-1 emotion-aware, same setup |
|---|---|---|---|
| Accuracy | 54.8% | **71.4%** | 71.4% |
| Macro-F1 | 0.534 | 0.723 | 0.717 |
| Both clips of a pair correct | 9/42 | 21/42 | 20/42 |
| Recall P / C / E | 29.6 / 53.3 / 81.5 | 77.8 / 63.3 / 74.1 | 77.8 / 53.3 / 85.2 |
| McNemar emotion vs baseline | | 21 vs 7, p = 0.013 | 19 vs 5, p = 0.007 |

Same SER readings as before (tone accuracy 71%; 18 of 42 calm clips heard as emotional), which
remain the main source of audio errors.
