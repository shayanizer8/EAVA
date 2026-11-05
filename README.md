# Emotion-Aware Voice Agents

Emotion-Aware Voice Agents is a final-year project that takes live caller audio, runs
speech-to-text with Faster-Whisper and speech-emotion recognition with a wav2vec2-class
model in parallel, and fuses their outputs into structured context. A small fine-tuned
decision model chooses `Proceed`, `Clarify`, or `Escalate`; a response LLM phrases the
spoken reply, which text-to-speech speaks. Day 1 provides only the repository skeleton,
Python environment, and self-check script.

See [shared contracts](shared/contracts/README.md) for the versioned pipeline data shapes.

## Folders

| Directory | Responsibility |
|---|---|
| `apps/caller-web` | Caller microphone permission, LiveKit room controls, and status UI. |
| `apps/research-tools` | Demo and results views, session records, and login. |
| `services/agent` | LiveKit participant, turn coordinator, response and escalation orchestration. |
| `services/perception` | ASR/SER adapters, audio-quality checks, and label mapping. |
| `services/policy` | Fusion serializer, LoRA inference, strict result parser, and fallbacks. |
| `research` | Scenario generation, annotation tools, training, evaluation, metrics, and reports. |
| `shared/contracts` | Versioned events, API schemas, enums, and validation rules. |
| `tests` | Automated tests. |
| `configs` | Environment and experiment configuration. |
| `scripts` | Command-line helper scripts. |
| `requirements` | Dependency lists. |

## Setup

Install Python 3.11 or newer. Run these commands from the repository root in PowerShell,
using your Python installation's full path if `python` is not on PATH:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/base.txt
python -m pip install -r requirements/dev.txt
python -m pip install -r requirements/ml.txt
python -m pip install -e .
Copy-Item .env.example .env
python scripts/check_env.py
pytest
ruff check .
```

If activation is unavailable, run Python, pytest, and Ruff directly from
`.venv\Scripts\`. Fill in your local `.env` values after copying the example; never
commit that file. The self-check prints only `SET` or `MISSING` for each variable.
Missing keys, FFmpeg, or a GPU produce warnings and are expected on an unconfigured
local machine. Missing base dependencies fail the check. Install the FFmpeg command-line
tool separately and put it on PATH for later audio work.

On a machine without a GPU, install the CPU build first with
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`, then run
`pip install -r requirements/ml.txt`. On Colab, Kaggle, or a GPU machine, run
`pip install -r requirements/ml.txt` directly. Do not configure CUDA locally. GPU training
in Phase 6 runs outside the local machine in Colab, Kaggle, or the university cluster.

## Conventions

- Use Python 3.11 as the project baseline; Python 3.11 or newer is supported.
- Audio is 16 kHz mono WAV.
- All timings are in milliseconds.
- Record model IDs and versions in files under `configs/`.
- Never commit secrets.

## Git rules

- Work on feature branches.
- Any change under `shared/contracts` needs a pull request reviewed by the other two members.

## Policy training dataset

Scenario pairs are authored as CSV files (one row per pair, columns in `SCENARIO_COLUMNS`)
and kept under `research/scenarios/`. Check each file, then expand all of them into the
training JSONL:

```powershell
python scripts/validate_scenarios.py research/scenarios/welfare_medium.csv
python scripts/build_dataset.py research/scenarios --out data/policy_dataset.jsonl
```

Each pair becomes 17 examples by default: for both the calm and the other tone, 5 clear,
2 mixed, and 1 low-confidence wrong-top synthetic SER readings, plus 1 example with SER
unavailable. About 240 pairs give roughly 4,000 examples. Splits are 70/15/15 by scenario
family within each domain and risk tier. The build writes `policy_dataset.manifest.json`
with the seed, counts, and file hashes. `data/` is not committed.

## Day 1 scope

Application and service folders are placeholders. Databases, FastAPI, Docker, React,
model and dataset code, and contract schemas are introduced in later phases.
