"""HTTP wrapper around the Engine for a GPU machine (Modal, or a teammate's GPU PC).

The main API calls it when configs/app.yaml sets pipeline.mode to "remote". Requests carry a
shared token (EAVA_GPU_TOKEN) so the public URL cannot be used by others.

Run on a local GPU machine with:
    EAVA_GPU_TOKEN=... uvicorn services.gpu.server:build --factory --host 0.0.0.0 --port 8001
"""

import base64
import io
import os
import threading
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from services.agent.engine import AGENTS, Engine, EngineSettings
from services.agent.replies import AgentWriter, Turn
from services.agent.script import situation as find_situation
from services.agent.speech import audio_mime
from services.agent.turn import CallState, plan_turn
from services.perception.audio import load_audio
from shared.contracts import Domain


class AnalyzeRequest(BaseModel):
    audio_b64: str
    domain: Domain
    agent_question: str
    agents: list[str] = list(AGENTS)


class SpeakRequest(BaseModel):
    text: str


class HistoryTurn(BaseModel):
    role: str
    text: str


class TurnRequest(AnalyzeRequest):
    """A whole live-call turn in one request: decide, word the reply, and speak it."""

    situation: str | None = None
    step: int = 0
    clarify_count: int = 0
    max_clarify: int = 2
    history: list[HistoryTurn] = []


def app_config(root: Path = Path(".")) -> dict:
    return yaml.safe_load((root / "configs/app.yaml").read_text(encoding="utf-8"))


def model_runs(root: Path = Path(".")) -> tuple[Path, Path]:
    """The decision models named in configs/app.yaml, so the worker and the app match."""
    pipeline = app_config(root)["pipeline"]
    return root / pipeline["emotion_run"], root / pipeline["baseline_run"]


def default_settings(root: Path = Path(".")) -> EngineSettings:
    emotion_run, baseline_run = model_runs(root)
    return EngineSettings(
        perception_config=root / "configs/perception.yaml",
        emotion_run=emotion_run,
        baseline_run=baseline_run,
        asr_model=os.environ.get("EAVA_ASR_MODEL") or None,
    )


def default_writer(root: Path = Path(".")) -> AgentWriter:
    """The response LLM with the app's settings; its key comes from the worker's secret."""
    replies = app_config(root)["replies"]
    return AgentWriter(
        os.environ.get("GEMINI_API_KEY", ""),
        replies["model"],
        replies["timeout_s"],
        replies.get("thinking_level") or None,
    )


def create_app(engine: Engine, token: str, writer: AgentWriter | None = None) -> FastAPI:
    api = FastAPI(title="EAVA GPU worker")
    lock = threading.Lock()  # one turn at a time on the GPU

    def check(authorization: str | None) -> None:
        if not token or authorization != f"Bearer {token}":
            raise HTTPException(401, "invalid GPU token")

    @api.get("/info")
    def info(authorization: str | None = Header(default=None)) -> dict:
        check(authorization)
        return engine.info()

    @api.post("/analyze")
    def analyze(request: AnalyzeRequest, authorization: str | None = Header(default=None)):
        check(authorization)
        if not set(request.agents) <= set(AGENTS) or not request.agents:
            raise HTTPException(422, "agents must be emotion and/or baseline")
        audio = load_audio(io.BytesIO(base64.b64decode(request.audio_b64)))
        with lock:
            return engine.analyze(
                audio, request.domain, request.agent_question, tuple(request.agents)
            )

    @api.post("/speak")
    def speak(request: SpeakRequest, authorization: str | None = Header(default=None)):
        check(authorization)
        with lock:
            audio = engine.speak(request.text)
        return {
            "audio_b64": base64.b64encode(audio).decode() if audio else None,
            "audio_mime": audio_mime(audio),
        }

    @api.post("/turn")
    def turn(request: TurnRequest, authorization: str | None = Header(default=None)):
        """Analyze the answer, then (if words were heard) plan, word and speak the reply. The
        LLM is called outside the GPU lock so another call's models are not held up."""
        check(authorization)
        if not set(request.agents) <= set(AGENTS) or "emotion" not in request.agents:
            raise HTTPException(422, "agents must include emotion")
        try:
            chosen = find_situation(request.domain, request.situation)
        except KeyError as error:
            raise HTTPException(422, str(error)) from error
        audio = load_audio(io.BytesIO(base64.b64decode(request.audio_b64)))
        with lock:
            analysis = engine.analyze(
                audio, request.domain, request.agent_question, tuple(request.agents)
            )
        if not analysis["transcript"].strip():
            return {"analysis": analysis, "plan": None, "audio_b64": None, "audio_mime": None}
        state = CallState(
            situation=chosen,
            step=request.step,
            clarify_count=request.clarify_count,
            max_clarify=request.max_clarify,
            history=tuple(Turn(t.role, t.text) for t in request.history),
        )
        plan = plan_turn(writer or default_writer(), request.domain, state, analysis)
        started = time.perf_counter()
        with lock:
            spoken = engine.speak(plan.text)
        analysis["latency_ms"]["reply"] = plan.reply_ms
        analysis["latency_ms"]["speech"] = round((time.perf_counter() - started) * 1000)
        return {
            "analysis": analysis,
            "plan": plan.to_dict(),
            "audio_b64": base64.b64encode(spoken).decode() if spoken else None,
            "audio_mime": audio_mime(spoken),
        }

    return api


def build() -> FastAPI:
    """App factory for uvicorn --factory: loads the models, then serves."""
    engine = Engine(default_settings())
    engine.warm_up()
    return create_app(engine, os.environ.get("EAVA_GPU_TOKEN", ""), default_writer())
