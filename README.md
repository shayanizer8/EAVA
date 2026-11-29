# Emotion-Aware Voice Agents

Emotion-Aware Voice Agents is a final-year project that takes live caller audio, runs
speech-to-text with Faster-Whisper and speech-emotion recognition with a wav2vec2-class
model in parallel, and fuses their outputs into structured context. A small fine-tuned
decision model chooses `Proceed`, `Clarify`, or `Escalate`; a response LLM phrases the
spoken reply, which text-to-speech speaks.

See [shared contracts](shared/contracts/README.md) for the versioned pipeline data shapes.

## Folders

| Directory | Responsibility |
|---|---|
| `apps/web` | React app: call screens, login, Demo and Results, Session Records. |
| `services/api` | FastAPI backend, SQLite session store, researcher login, demo data. |
| `services/agent` | Engine (perception + both policies), call script, reply writer, Kokoro TTS. |
| `services/gpu` | The same engine as an HTTP GPU worker, deployable on Modal. |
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

- Commit directly to `master`; the team does not use feature branches.
- Tell the other two members before changing anything under `shared/contracts`, and bump
  `SCHEMA_VERSION` as described in its README.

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

## Policy training

The decision policy is Qwen2.5-1.5B-Instruct with LoRA adapters and a three-way
classification head (Proceed, Clarify, Escalate). Two runs share identical settings:
`configs/policy_emotion.yaml` sees the SER scores; `configs/policy_baseline.yaml` sees only
the domain, the agent's question, and the transcript. The checkpoint is chosen on the
validation split; the test split is only predicted once training has finished.

Training runs on Kaggle with `notebooks/train_policy_kaggle.ipynb` (GPU T4, Internet on,
secret `GITHUB_TOKEN`). The same steps work on any GPU machine:

```powershell
python scripts/build_dataset.py research/scenarios
python scripts/train_policy.py --config configs/policy_emotion.yaml
python scripts/train_policy.py --config configs/policy_baseline.yaml
python scripts/evaluate_policy.py --split test
```

Each run folder in `runs/` holds the adapter, the config, validation and test predictions,
and `train_summary.json` with per-epoch scores and single-utterance latency.
`evaluate_policy.py` prints accuracy, macro-F1, paired correctness, per-class recall, and
McNemar's test. `analyze_policy.py --split validation|test` adds confusion matrices,
accuracy by emotion profile, tone, domain, risk tier and rationale, a pair-level McNemar
test, a family-bootstrap 95% CI for the accuracy gain, and the hardest cases. Make tuning
decisions from the validation analysis only; the test split is the final score. For a quick CPU check, add
`--base-model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --limit 64 --epochs 1`.

## Real-audio evaluation

The trained policies are tested on real audio. Each test-split scenario pair is spoken
twice by Gemini TTS (`gemini-3.8-flash-tts`): once calm, once in the pair's other tone.
The sentence is sent verbatim and the emotion goes only in Gemini's unspoken
`speech_metadata.style` field. Both clips of a pair share one voice (Achernar, Kore,
Fenrir, or Puck, one per scenario family). Gemini won a listening bake-off against
ElevenLabs v3 and Fish Audio S2, whose fear clips sounded calm; `scripts/tts_bakeoff.py`
auditions Gemini voices and styles on one pair.

Perception uses Faster-Whisper and the pretrained
`ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` SER model. Its eight RAVDESS
labels are folded into the project's four tones by the versioned label map in
`configs/perception.yaml`. ASR and SER run concurrently; if SER fails or times out, the
turn falls back to transcript-only evidence.

```powershell
python scripts/generate_tts_clips.py --dry-run   # 84 clips for the 42 test pairs
python scripts/generate_tts_clips.py             # GEMINI_API_KEY in .env; never regenerates
python scripts/check_clips.py                    # ASR word check + listening sheet qc.csv
python scripts/evaluate_audio.py --asr-model small.en   # CPU; omit on a GPU for large-v3
```

Clips are accepted only on the ASR word check and human listening, never on SER output,
so clip selection cannot favour the emotion model. Audio goes to `data/audio_gemini/`
(not committed). The evaluation writes `runs/audio_eval/summary.json` (both policies, an
oracle-transcript ablation, ASR word error rate, SER tone accuracy and confusion,
latency) and `clips.jsonl` with every clip's evidence and decisions.

## Web app

One FastAPI server (`services/api`) serves the React app (`apps/web`) and the API. Callers
use the call screens without an account; researchers sign in for Demo and Results and
Session Records. Calls, turns, and escalation events are stored in SQLite
(`data/eava.db`); caller audio is not kept, only its hash.

```powershell
python -m pip install -r requirements/app.txt
cd apps\web; npm install; npm run build; cd ..\..
python scripts/create_researcher.py you@example.com     # asks for a password
python -m uvicorn services.api.app:app --port 8000      # open http://127.0.0.1:8000
```

A call is a short guided interview, because the policy was trained on one agent question
and the caller's answer. Each domain has three situations (`services/agent/script.py`), for
example a held transfer, savings moved during a phone call, or a prize fee; each has its own
facts, three goals, and a caller card telling whoever plays the caller who they are and
what to try saying. The Start Call screen picks one, or a random one. The browser detects the end of each sentence and uploads
it; the server runs Whisper and SER in parallel, then both policies (the emotion-aware one
acts, the baseline is only logged). The response LLM (`services/agent/replies.py`, a
Gemini text model) then words the agent's whole turn. It receives the domain context
(`services/agent/script.py`: persona, purpose, situation, what each action means there,
safety and style rules), the full conversation, how the caller's voice sounded, the
policy's decision as final, and the turn's task (ask the next goal, verify, hand off, or
close). Replies are checked against the action (Clarify asks exactly one question,
Escalate asks none, no credential requests); otherwise fixed fallback wording is used.
Kokoro-82M speaks the reply (the browser's voice if Kokoro is missing). The policy sees
the agent's actual question, without greetings or acknowledgements.

The policy sees one question and answer at a time, so it cannot tell when it keeps asking
for clarification. A guardrail (`calls.max_clarify`, default 2) turns a third Clarify on
the same question into Escalate; the session record keeps the policy's own decision. During
a call, "Show decisions" opens a panel with each answer's transcript, voice reading, and both
agents' decisions on the same input, and says when the voice changed the decision.

Where the models run is set in `configs/app.yaml`:

- `pipeline.mode: local` runs them in the API process (Whisper `small.en` on a CPU).
- `pipeline.mode: remote` (the default) sends each turn to a GPU worker (`services/gpu`):
  Modal (`services/gpu/modal_app.py` has the deploy steps) or any GPU PC running
  `uvicorn services.gpu.server:build --factory`. Set `EAVA_GPU_URL` and `EAVA_GPU_TOKEN` in
  `.env`. If the worker is unreachable, the turn runs locally instead.

In remote mode one request per caller answer does the whole turn on the worker (Whisper
large-v3 and SER, both policies, the reply from the LLM, and Kokoro speech), over a
connection kept open between turns. Caller audio goes up as 16 kHz FLAC (lossless) and
the reply comes back as MP3. The worker needs `EAVA_GPU_TOKEN` and `GEMINI_API_KEY` in
its Modal secret `eava-gpu`. The LLM reply has a hard 3 s limit (`replies.timeout_s`) and
asks Gemini for minimal thinking, which cut its median from 5.3 s to 1.2 s.

Measured whole turns (from the end of the caller's answer to the reply audio arriving,
laptop in Pakistan, 7 turns each, 2026-11-29):

| | Laptop CPU (local) | Modal GPU (remote) |
|---|---|---|
| Whole turn, median (range) | 14.7 s (12.4-18.9) | 6.0 s (4.4-8.6) |
| Decision: ASR, SER, policy | about 6 s | 0.4 s (L4), 0.85 s (T4/A10G) |
| Kokoro speech | 3.3-6.7 s | 0.3-0.45 s |
| Gemini reply | 0.9-3 s | 0.8-3 s |
| Network | - | about 2-3 s (Pakistan to Modal's US region) |

Demo-day checklist (Modal):

1. Start the app (`python -m uvicorn services.api.app:app --port 8000`) and open
   `http://127.0.0.1:8000/api/health`. Modal stops the worker after 10 idle minutes and a
   cold start takes about 1-2 minutes, so refresh until `pipeline.state` is `ready`.
2. Do one test call; the first turn after a cold start is slower.
3. Keep making calls; each request keeps the worker warm for 10 more minutes.
4. No internet or Modal down: the app falls back to the laptop automatically (slower), or
   set `pipeline.mode: local`.
5. After changing models or `configs/app.yaml`, redeploy:
   `.venv\Scripts\modal deploy services/gpu/modal_app.py`.

The Demo and Results screen shows each stored test pair's clips, the decisions recorded
in the audio evaluation of the models in use (`demo.audio_results`), and can rerun a clip live through the
full pipeline. Results export as CSV or JSON.
