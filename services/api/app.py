"""EAVA web API: live calls, the side-by-side demo, session records, and researcher login.

Run from the repository root:
    .venv\\Scripts\\python -m uvicorn services.api.app:app --port 8000
The built web app (apps/web/dist) is served from the same address when it exists.
"""

import base64
import hashlib
import os
import random
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import yaml
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from services.agent.engine import EngineSettings
from services.agent.replies import AgentWriter, Turn, last_question
from services.agent.script import CONTEXTS, situation
from services.agent.speech import audio_mime
from services.agent.turn import CallState
from services.api import auth
from services.api.db import Database, now
from services.api.demo import DemoData
from services.api.pipeline import LocalPipeline, PipelineError, RemotePipeline
from shared.contracts import Action, Domain
from shared.contracts.models import ACTION_CAUTION

load_dotenv(".env")
CONFIG_PATH = Path(os.environ.get("EAVA_APP_CONFIG", "configs/app.yaml"))
CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
CONFIG_VERSION = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()[:12]
WEB_DIST = Path("apps/web/dist")

_p = CONFIG["pipeline"]
_local = LocalPipeline(
    EngineSettings(
        perception_config=Path(_p["perception_config"]),
        emotion_run=Path(_p["emotion_run"]),
        baseline_run=Path(_p["baseline_run"]),
        asr_model=_p.get("local_asr_model"),
        tts_voice=CONFIG["tts"]["voice"],
        tts_enabled=CONFIG["tts"]["enabled"],
    )
)
_gpu_url = os.environ.get("EAVA_GPU_URL", "")
PIPELINE = (
    RemotePipeline(_gpu_url, os.environ.get("EAVA_GPU_TOKEN", ""), _local)
    if _p["mode"] == "remote" and _gpu_url
    else _local
)
DB = Database(CONFIG["storage"]["database"])
SECRET = auth.load_secret()
WRITER = AgentWriter(
    os.environ.get("GEMINI_API_KEY", ""),
    CONFIG["replies"]["model"],
    CONFIG["replies"]["timeout_s"],
    CONFIG["replies"].get("thinking_level") or None,
)
MAX_CLARIFY = int(CONFIG["calls"].get("max_clarify", 2))
DEMO = DemoData(
    Path(CONFIG["demo"]["manifest"]),
    Path(CONFIG["demo"]["audio_results"]),
    Path(CONFIG["demo"]["text_results"]),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    PIPELINE.start()  # models load in the background; /api/health reports progress
    yield


app = FastAPI(title="Emotion-Aware Voice Agent", lifespan=lifespan)


def researcher(authorization: Annotated[str | None, Header()] = None) -> str:
    token = (authorization or "").removeprefix("Bearer ").strip()
    email = auth.read_token(token, SECRET) if token else None
    if email is None or DB.researcher(email) is None:
        raise HTTPException(401, "Please sign in.")
    return email


Researcher = Annotated[str, Depends(researcher)]


def _audio_fields(audio: bytes | None) -> dict:
    return {
        "agent_audio_b64": base64.b64encode(audio).decode() if audio else None,
        "agent_audio_mime": audio_mime(audio),
    }


def _speech(text: str) -> dict:
    return _audio_fields(PIPELINE.speak(text))


def _offset_ms(session: dict) -> int:
    started = datetime.fromisoformat(session["started_at"])
    return int((datetime.now(UTC) - started).total_seconds() * 1000)


def _analyze(wav: bytes, domain: Domain, question: str, agents: tuple[str, ...]) -> dict:
    try:
        return PIPELINE.analyze(wav, domain, question, agents)
    except PipelineError as error:
        raise HTTPException(503, f"Models unavailable: {error}") from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(400, f"Could not process the audio: {error}") from error


# Health and auth ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict:
    return {
        "pipeline": PIPELINE.status(),
        "replies": {
            "mode": "llm" if WRITER.api_key else "template",
            "model": WRITER.model,
            "last_error": WRITER.last_error,
        },
        "config_version": CONFIG_VERSION,
    }


class Login(BaseModel):
    email: str
    password: str


@app.post("/api/auth/login")
def login(body: Login) -> dict:
    account = DB.researcher(body.email.strip())
    if account is None or not auth.verify_password(body.password, account["password_hash"]):
        raise HTTPException(401, "Incorrect email or password entered.")
    return {"token": auth.issue_token(account["email"], SECRET), "email": account["email"]}


@app.get("/api/auth/me")
def me(email: Researcher) -> dict:
    return {"email": email}


# Live calls (caller side, no login) ---------------------------------------------------------


class StartCall(BaseModel):
    domain: Domain
    consent: bool = True
    # A situation id from /api/situations, "random", or None for the domain's default.
    situation: str | None = None


def _situation_view(item, domain: Domain | None = None) -> dict:
    agent = CONTEXTS[domain] if domain else None
    return {
        **({"agent": {"name": agent.agent_name, "role": agent.agent_role}} if agent else {}),
        "id": item.id,
        "title": item.title,
        "summary": item.summary,
        "caller_role": item.caller_role,
        "try_lines": [{"hint": hint, "line": line} for hint, line in item.try_lines],
    }


def _shown(domain: Domain) -> list:
    """The situations offered for a domain (calls.situations_shown), in script order."""
    wanted = (CONFIG["calls"].get("situations_shown") or {}).get(domain.value)
    options = CONTEXTS[domain].situations
    shown = [item for item in options if wanted is None or item.id in wanted]
    return shown or list(options)


@app.get("/api/situations")
def situations() -> dict:
    """The situations offered on the Start Call screen, with the caller card for whoever
    plays the caller."""
    return {
        domain.value: [_situation_view(item, domain) for item in _shown(domain)]
        for domain in CONTEXTS
    }


@app.post("/api/calls")
def start_call(body: StartCall) -> dict:
    shown = _shown(body.domain)
    if body.situation is None:
        chosen = shown[0]
    elif body.situation == "random":
        chosen = random.choice(shown)
    else:
        try:
            chosen = situation(body.domain, body.situation)
        except KeyError as error:
            raise HTTPException(422, str(error)) from error
    opening = WRITER.opening(body.domain, chosen)
    session = DB.create_session(
        body.domain.value,
        body.consent,
        CONFIG_VERSION,
        PIPELINE.name,
        last_question(opening.text),
        situation=chosen.id,
    )
    DB.add_turn(session["id"], "agent", 0, opening.text, reply_source=opening.source)
    return {
        "session_id": session["id"],
        "code": f"S-{session['number']:04d}",
        "situation": _situation_view(chosen, body.domain),
        "agent_text": opening.text,
        **_speech(opening.text),
    }


def _history(session_id: str) -> list[Turn]:
    return [Turn(t["role"], t["text"]) for t in DB.turns(session_id)]


@app.post("/api/calls/{session_id}/turns")
def caller_turn(session_id: str, audio: Annotated[UploadFile, File()]) -> dict:
    session = DB.session(session_id)
    if session is None or session["status"] != "Active":
        raise HTTPException(404, "This call is not active.")
    wav = audio.file.read()
    offset = _offset_ms(session)
    domain = Domain(session["domain"])
    agents = ("emotion", "baseline") if CONFIG["calls"]["log_baseline"] else ("emotion",)
    state = CallState(
        situation=situation(domain, session["situation"]),
        step=session["step"],
        clarify_count=session["clarify_count"],
        max_clarify=MAX_CLARIFY,
        history=tuple(_history(session_id)),
    )
    # One call does the whole turn: decision, reply wording and speech. With a remote GPU
    # worker that is a single network round trip.
    try:
        outcome = PIPELINE.turn(wav, domain, session["last_question"], agents, state, WRITER)
    except PipelineError as error:
        raise HTTPException(503, f"Models unavailable: {error}") from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(400, f"Could not process the audio: {error}") from error
    result, plan = outcome["analysis"], outcome["plan"]
    if plan is None:
        return {"status": "no_speech"}  # nothing recognizable: keep listening

    action, guardrail = Action(plan["action"]), plan["guardrail"]
    caller_turn_id = DB.add_turn(
        session_id,
        "caller",
        offset,
        result["transcript"],
        action=action.value,
        baseline_action=result["decisions"].get("baseline", {}).get("action"),
        decision={
            "agents": result["decisions"],
            "served_by": result.get("served_by", "local"),
            **({"guardrail": guardrail} if guardrail else {}),
        },
        emotion=result["emotion"],
        top_tone=result["top_tone"],
        ser_confidence=result["ser_confidence"],
        degraded=int(result["degraded"]),
        ser_error=result["ser_error"],
        latency=result["latency_ms"],
        audio_hash=hashlib.sha256(wav).hexdigest(),
    )
    escalated = bool(session["escalated"])
    if action == Action.ESCALATE:
        escalated = True
        DB.add_escalation(
            session_id,
            caller_turn_id,
            _escalation_reason(result, bool(guardrail)),
            _urgency(result),
            {
                "transcript": result["transcript"],
                "emotion": result["emotion"],
                "action_probs": result["decisions"]["emotion"]["probs"],
            },
        )
    text = plan["text"]
    DB.update_session(
        session_id,
        step=plan["step"],
        last_question=last_question(text),
        escalated=int(escalated),
        clarify_count=plan["clarify_count"],
    )
    DB.add_turn(
        session_id,
        "agent",
        _offset_ms(session),
        text,
        action=action.value,
        reply_source=plan["reply_source"],
    )
    if plan["done"]:
        # The call ends with this reply (hand-off or closing); record it now rather than
        # relying on the browser, which may be closed before it reports the end.
        DB.update_session(session_id, status="Completed", ended_at=now())
    return {
        "status": "ok",
        "transcript": result["transcript"],
        "emotion": result["emotion"],
        "top_tone": result["top_tone"],
        "degraded": result["degraded"],
        "action": action.value,
        # Evidence for the live panel: both agents' decisions on this same input.
        "decisions": result["decisions"],
        "policy_action": plan["policy_action"],
        "guardrail": guardrail,
        "ser_confidence": result["ser_confidence"],
        "escalated": escalated,
        "done": plan["done"],
        "agent_text": text,
        **_audio_fields(outcome["audio"]),
        "latency_ms": result["latency_ms"],
    }


@app.post("/api/calls/{session_id}/end")
def end_call(session_id: str) -> dict:
    session = DB.session(session_id)
    if session is None:
        raise HTTPException(404, "Unknown call.")
    if session["status"] == "Active":
        DB.update_session(session_id, status="Completed", ended_at=now())
        session = DB.session(session_id)
    return {
        "duration_s": _duration_s(session),
        "code": f"S-{session['number']:04d}",
        "escalated": bool(session["escalated"]),
    }


def _escalation_reason(result: dict, guardrail: bool = False) -> str:
    if guardrail:
        return (
            f"Guardrail: the policy chose Clarify {MAX_CLARIFY + 1} times in a row on the same "
            "question, so the call was handed to a person."
        )
    emotion = result["emotion"]
    if emotion is None:
        return "Escalated on the transcript alone (voice emotion unavailable)."
    top = sorted(emotion.items(), key=lambda kv: kv[1], reverse=True)[:2]
    signals = " and ".join(f"{name} {score:.0%}" for name, score in top)
    return f"Policy chose Escalate. Strongest voice signals: {signals}."


def _urgency(result: dict) -> str:
    emotion = result["emotion"] or {}
    return "High" if emotion.get("fear", 0) + emotion.get("distress", 0) >= 0.6 else "Medium"


def _duration_s(session: dict) -> int:
    end = datetime.fromisoformat(session["ended_at"]) if session["ended_at"] else datetime.now(UTC)
    return int((end - datetime.fromisoformat(session["started_at"])).total_seconds())


# Session records (researchers) -----------------------------------------------------------


def _summaries() -> list[dict]:
    by_session: dict[str, list[dict]] = {}
    for turn in DB.all_caller_turns():
        by_session.setdefault(turn["session_id"], []).append(turn)
    summaries = []
    for session in DB.sessions():
        turns = by_session.get(session["id"], [])
        actions = [Action(t["action"]) for t in turns if t["action"]]
        tones = Counter(t["top_tone"] for t in turns if t["top_tone"])
        summaries.append(
            {
                "id": session["id"],
                "code": f"S-{session['number']:04d}",
                "domain": session["domain"],
                "situation": _situation_title(session),
                "started_at": session["started_at"],
                "status": session["status"],
                "duration_s": _duration_s(session),
                "caller_turns": len(turns),
                # The most cautious action taken in the call.
                "final_action": max(actions, key=ACTION_CAUTION.get).value if actions else None,
                "dominant_emotion": tones.most_common(1)[0][0] if tones else None,
                "degraded_turns": sum(t["degraded"] for t in turns),
            }
        )
    return summaries


def _situation_title(session: dict) -> str | None:
    try:
        return situation(Domain(session["domain"]), session.get("situation")).title
    except (KeyError, ValueError):
        return None


@app.get("/api/sessions")
def list_sessions(
    _: Researcher,
    days: int | None = None,
    action: str | None = None,
    emotion: str | None = None,
    degraded: bool = False,
) -> list[dict]:
    rows = _summaries()
    if days:
        cutoff = datetime.now(UTC) - timedelta(days=days)
        rows = [r for r in rows if datetime.fromisoformat(r["started_at"]) >= cutoff]
    if action:
        rows = [r for r in rows if r["final_action"] == action]
    if emotion:
        rows = [r for r in rows if r["dominant_emotion"] == emotion]
    if degraded:
        rows = [r for r in rows if r["degraded_turns"]]
    return rows


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str, _: Researcher) -> dict:
    summary = next((s for s in _summaries() if s["id"] == session_id), None)
    if summary is None:
        raise HTTPException(404, "Unknown session.")
    return summary | {"turns": DB.turns(session_id), "escalations": DB.escalations(session_id)}


class DeleteSessions(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


@app.post("/api/sessions/delete")
def delete_sessions(body: DeleteSessions, _: Researcher) -> dict:
    return {"deleted": DB.delete_sessions(list(dict.fromkeys(body.ids)))}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, _: Researcher) -> dict:
    DB.delete_session(session_id)
    return {"deleted": session_id}


# Side-by-side demo and results (researchers) --------------------------------------------


@app.get("/api/demo/scenarios")
def scenarios(_: Researcher) -> list[dict]:
    return DEMO.scenarios()


@app.get("/api/demo/audio/{clip_id}")
def clip_audio(clip_id: str, _: Researcher) -> FileResponse:
    clip = DEMO.clips().get(clip_id)
    if clip is None:
        raise HTTPException(404, "Unknown clip.")
    return FileResponse(clip.path, media_type="audio/wav")


@app.post("/api/demo/run/{clip_id}")
def run_clip(clip_id: str, _: Researcher) -> dict:
    """Run one stored clip through the full pipeline now, with both agents on identical input."""
    clip = DEMO.clips().get(clip_id)
    if clip is None:
        raise HTTPException(404, "Unknown clip.")
    domain = Domain(clip.domain)
    result = _analyze(
        Path(clip.path).read_bytes(), domain, clip.agent_prompt, ("emotion", "baseline")
    )
    for decision in result["decisions"].values():
        # A single exchange from the test set: its own question, not the live-call situation.
        history = [Turn("agent", clip.agent_prompt), Turn("caller", result["transcript"])]
        started = time.perf_counter()
        reply = WRITER.reply(domain, Action(decision["action"]), history, result["emotion"])
        decision["reply"], decision["reply_source"] = reply.text, reply.source
        decision["reply_ms"] = round((time.perf_counter() - started) * 1000)
    # Proof that this ran now, and where: shown next to the live result.
    where = PIPELINE if result.get("served_by") == "remote" else _local
    info = where.status().get("info") or {}
    result["run"] = {
        "served_by": result.get("served_by", "local"),
        "device": info.get("device_name") or info.get("device"),
        "asr": info.get("asr"),
        "ran_at": now(),
    }
    return result


@app.get("/api/results")
def results(_: Researcher) -> dict:
    return DEMO.results()


@app.get("/api/results/export")
def export(_: Researcher, format: str = "csv"):
    if format == "json":
        return DEMO.results()
    return PlainTextResponse(
        DEMO.export_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=eava_results.csv"},
    )


# Web app ----------------------------------------------------------------------------------

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        root = WEB_DIST.resolve()
        file = (root / path).resolve()
        inside = file.is_relative_to(root) and file.is_file()
        return FileResponse(file if path and inside else root / "index.html")
