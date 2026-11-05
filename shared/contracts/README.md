# Shared contracts

`SCHEMA_VERSION` is **`0.2`**. These Pydantic v2 contracts define the data passed
between perception, fusion, policy, and scenario authoring. Scores are never rounded here.

## Enums

- All five enums use Python 3.11's `StrEnum`; string conversion and formatting return their values.
- `Domain`: `WelfareCheck` or `SuspiciousTransaction`.
- `RiskTier`: `Low`, `Medium`, or `High`.
- `Tone`: `Calm`, `Distress`, `Fear`, or `Sarcasm`.
- `Action`: `Proceed`, `Clarify`, or `Escalate`; parsing is case-sensitive.
- `RationaleCode`: `no_safety_concern`, `high_distress`, `literal_emotion_conflict`,
  `insufficient_evidence`, or `explicit_risk`, explaining an authored pair's decisions.
- `Split`: `train`, `validation`, or `test`.
- `EmotionProfile`: `clear`, `mixed`, `wrong_top`, or `unavailable`; how a training
  example's synthetic SER evidence was generated.

## Models

- `EmotionScores`: four scores in [0, 1], summing to 1 within an absolute tolerance of 0.001.
- `QualityFlags`: nonnegative duration in milliseconds, clipping status, and speech probability.
- `PerceptionResult`: transcript and ASR timing, with optional SER evidence and audio quality;
  emotion, top label, and SER confidence must be present or absent together.
- `FusionContext`: versioned domain, transcript, optional emotion and confidence, and preceding turns;
  the availability flag must match the emotion's presence, and confidence requires emotion.
- `PolicyOutput`: exactly one action field, with extra fields forbidden.
- `PolicyDecision`: a policy output plus optional probabilities supplied by our code;
  probabilities must be in [0, 1], cover exactly the three actions, and sum to 1 within 0.001.
- `ScenarioRow`: identifiers, domain, risk, the agent's preceding question, sentence,
  contrasting tone, two actions, and rationale. Text is stripped; identifiers, prompt, and
  sentence must be nonempty; the prompt has at most 20 and the sentence at most 15
  whitespace-separated words; the other tone cannot be Calm. Label rules:
  - `other_action` is never less cautious than `calm_action` (Proceed < Clarify < Escalate).
  - `no_safety_concern`: both actions are Proceed.
  - `explicit_risk`: both actions are the same and not Proceed.
  - `high_distress`, `literal_emotion_conflict`, `insufficient_evidence`: actions differ;
    `insufficient_evidence` also requires `other_action` Clarify.
  - `fallback_action` (used when SER is unavailable) is the shared action, otherwise Clarify.
- `PolicyExample`: one training row: identifiers, split, risk tier, true tone, emotion
  profile, rationale, the `FusionContext` the policy sees, and the gold action. The profile
  is `unavailable` exactly when the context has no emotion and the true tone is absent.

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

Any change to this folder needs a pull request. Bump `SCHEMA_VERSION` when fields or enum
values change; validation-only tightening needs a changelog entry only. Pull requests need
review by the other two members, as stated in the repository's Git rules.

## Changelog

- `0.2` (Day 3): Add `ScenarioRow.agent_prompt` and its CSV column; add `RationaleCode`
  `explicit_risk` and label-consistency rules; add required `FusionContext.domain`; add
  `Split`, `EmotionProfile`, and `PolicyExample` for the training dataset.

- `0.1` (Day 2b): Use `StrEnum` for value-based string formatting; enforce action probability
  ranges; strip scenario text and reject whitespace-only identifiers and sentences; make ML
  requirements portable by removing the CPU index and local version suffixes and pinning
  PyPI torch 2.14.1 and torchaudio 2.11.0, compatible through TorchAudio's stable ABI.
  No fields or enum values changed.
- `0.1`: Initial enums, models, scenario CSV loader, and validated JSON examples.
