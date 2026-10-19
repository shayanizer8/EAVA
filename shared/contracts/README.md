# Shared contracts

`SCHEMA_VERSION` is **`0.1`**. These Pydantic v2 contracts define the data passed
between perception, fusion, policy, and scenario authoring. Scores are never rounded here.

## Enums

- `Domain`: `WelfareCheck` or `SuspiciousTransaction`.
- `RiskTier`: `Low`, `Medium`, or `High`.
- `Tone`: `Calm`, `Distress`, `Fear`, or `Sarcasm`.
- `Action`: `Proceed`, `Clarify`, or `Escalate`; parsing is case-sensitive.
- `RationaleCode`: `no_safety_concern`, `high_distress`, `literal_emotion_conflict`,
  or `insufficient_evidence`, explaining an authored pair's decisions.

## Models

- `EmotionScores`: four scores in [0, 1], summing to 1 within an absolute tolerance of 0.001.
- `QualityFlags`: nonnegative duration in milliseconds, clipping status, and speech probability.
- `PerceptionResult`: transcript and ASR timing, with optional SER evidence and audio quality;
  emotion, top label, and SER confidence must be present or absent together.
- `FusionContext`: versioned transcript, optional emotion and confidence, and preceding turns;
  the availability flag must match the emotion's presence, and confidence requires emotion.
- `PolicyOutput`: exactly one action field, with extra fields forbidden.
- `PolicyDecision`: a policy output plus optional probabilities supplied by our code;
  probabilities must cover exactly the three actions and sum to 1 within 0.001.
- `ScenarioRow`: identifiers, domain, risk, sentence, contrasting tone, two actions, and rationale;
  the sentence has at most 15 whitespace-separated words, and the other tone cannot be Calm.

## CSV loading and examples

`SCENARIO_COLUMNS` lists the `ScenarioRow` fields in declaration order and is the required
CSV header. `load_scenarios_csv(path)` reads UTF-8 and returns valid rows and error messages.
Errors use `csv.DictReader.line_num`, the ending physical line for a multiline record.
Duplicate IDs include earlier invalid records; a row's validation error takes precedence
over its duplicate error. File, encoding, and CSV read errors propagate to the caller.

The JSON files in `examples/` show emotion-aware and fallback fusion contexts, perception
results, and policy output and decision objects. From the repository root, run:

```powershell
python scripts/validate_scenarios.py research/scenarios_sample.csv
```

## Versioning

Any change to this folder needs a pull request, a bump of `SCHEMA_VERSION`, and a changelog
entry in this README. Pull requests need review by the other two members, as stated in
the repository's Git rules.

## Changelog

- `0.1`: Initial enums, models, scenario CSV loader, and validated JSON examples.
