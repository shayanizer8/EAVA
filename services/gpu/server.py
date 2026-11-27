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
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from services.agent.engine import AGENTS, Engine, EngineSettings
from services.perception.audio import load_audio
from shared.contracts import Domain


class AnalyzeRequest(BaseModel):
    audio_b64: str
    domain: Domain
    agent_question: str
    agents: list[str] = list(AGENTS)


class SpeakRequest(BaseModel):
    text: str


def model_runs(root: Path = Path(".")) -> tuple[Path, Path]:
    """The decision models named in configs/app.yaml, so the worker and the app match."""
    pipeline = yaml.safe_load((root / "configs/app.yaml").read_text(encoding="utf-8"))["pipeline"]
    return root / pipeline["emotion_run"], root / pipeline["baseline_run"]


def default_settings(root: Path = Path(".")) -> EngineSettings:
    emotion_run, baseline_run = model_runs(root)
    return EngineSettings(
        perception_config=root / "configs/perception.yaml",
        emotion_run=emotion_run,
        baseline_run=baseline_run,
        asr_model=os.environ.get("EAVA_ASR_MODEL") or None,
    )


def create_app(engine: Engine, token: str) -> FastAPI:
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
        return {"audio_b64": base64.b64encode(audio).decode() if audio else None}

    return api


def build() -> FastAPI:
    """App factory for uvicorn --factory: loads the models, then serves."""
    engine = Engine(default_settings())
    engine.warm_up()
    return create_app(engine, os.environ.get("EAVA_GPU_TOKEN", ""))
