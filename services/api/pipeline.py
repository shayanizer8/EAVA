"""Where the models run: in this process (local) or on a GPU worker (remote).

Both expose the same calls and return the Engine's JSON, so the API does not care which one
answered. Remote mode falls back to local when the worker is unreachable, so a demo keeps
working without internet (slower on a CPU).
"""

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request

from services.agent.engine import Engine, EngineSettings
from services.perception.audio import load_audio
from shared.contracts import Domain


class PipelineError(RuntimeError):
    pass


class LocalPipeline:
    name = "local"

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.engine: Engine | None = None
        self.state, self.error = "idle", None
        self._lock = threading.Lock()
        self._loaded = threading.Event()

    def start(self) -> None:
        """Load the models in the background so the server starts immediately."""
        if self.state == "idle":
            self.state = "loading"
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            engine = Engine(self.settings)
            engine.warm_up()
            self.engine, self.state = engine, "ready"
        except Exception as error:  # noqa: BLE001 - reported through /api/health
            self.state, self.error = "error", f"{type(error).__name__}: {error}"
        finally:
            self._loaded.set()

    def status(self) -> dict:
        info = self.engine.info() if self.engine else None
        return {"mode": self.name, "state": self.state, "error": self.error, "info": info}

    def _ready_engine(self) -> Engine:
        self.start()
        self._loaded.wait()
        if self.engine is None:
            raise PipelineError(self.error or "models failed to load")
        return self.engine

    def analyze(self, wav: bytes, domain: Domain, question: str, agents: tuple[str, ...]) -> dict:
        engine = self._ready_engine()
        audio = load_audio(io.BytesIO(wav))
        with self._lock:
            return engine.analyze(audio, domain, question, agents)

    def speak(self, text: str) -> bytes | None:
        engine = self._ready_engine()
        with self._lock:
            return engine.speak(text)


class RemotePipeline:
    name = "remote"

    def __init__(self, url: str, token: str, fallback: LocalPipeline, timeout_s: float = 120):
        self.url, self.token, self.fallback, self.timeout_s = (
            url.rstrip("/"),
            token,
            fallback,
            timeout_s,
        )
        self.last_error: str | None = None
        self.info: dict | None = None

    def _call(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            method="POST" if body is not None else "GET",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read())

    def start(self) -> None:
        threading.Thread(target=self._probe, daemon=True).start()

    def _probe(self) -> None:
        try:
            self.info, self.last_error = self._call("/info"), None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            self.last_error = str(error)

    def status(self) -> dict:
        state = "ready" if self.info and not self.last_error else "unreachable"
        return {
            "mode": self.name,
            "state": state,
            "error": self.last_error,
            "info": self.info,
            "fallback": self.fallback.status() if state != "ready" else None,
        }

    def analyze(self, wav: bytes, domain: Domain, question: str, agents: tuple[str, ...]) -> dict:
        body = {
            "audio_b64": base64.b64encode(wav).decode(),
            "domain": domain.value,
            "agent_question": question,
            "agents": list(agents),
        }
        start = time.perf_counter()
        try:
            result = self._call("/analyze", body)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            self.last_error = str(error)
            result = self.fallback.analyze(wav, domain, question, agents)
            result["served_by"] = "local-fallback"
            return result
        self.last_error = None
        result["served_by"] = "remote"
        # Round trip including network, next to the GPU's own processing time.
        result["latency_ms"]["round_trip"] = round((time.perf_counter() - start) * 1000)
        return result

    def speak(self, text: str) -> bytes | None:
        try:
            audio = self._call("/speak", {"text": text}).get("audio_b64")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return self.fallback.speak(text)
        return base64.b64decode(audio) if audio else None
