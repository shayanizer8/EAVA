"""Where the models run: in this process (local) or on a GPU worker (remote).

Both expose the same calls and return the Engine's JSON, so the API does not care which one
answered. Remote mode falls back to local when the worker is unreachable, so a demo keeps
working without internet (slower on a CPU).
"""

import base64
import http.client
import io
import json
import threading
import time
import urllib.error
import urllib.parse

from services.agent.engine import Engine, EngineSettings
from services.agent.replies import AgentWriter
from services.agent.turn import CallState, plan_turn
from services.perception.audio import compact_for_upload, load_audio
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

    def turn(
        self,
        wav: bytes,
        domain: Domain,
        question: str,
        agents: tuple[str, ...],
        state: CallState,
        writer: AgentWriter,
    ) -> dict:
        """A whole live-call turn: analysis, then (if words were heard) the plan and speech."""
        analysis = self.analyze(wav, domain, question, agents)
        if not analysis["transcript"].strip():
            return {"analysis": analysis, "plan": None, "audio": None}
        plan = plan_turn(writer, domain, state, analysis)
        started = time.perf_counter()
        audio = self.speak(plan.text)
        analysis["latency_ms"]["reply"] = plan.reply_ms
        analysis["latency_ms"]["speech"] = round((time.perf_counter() - started) * 1000)
        return {"analysis": analysis, "plan": plan.to_dict(), "audio": audio}


class KeepAlive:
    """One HTTPS connection to the worker, kept open between requests. A new connection costs
    several round trips (TCP and TLS handshakes); from Pakistan to Modal's US region that
    measured about 0.9 s per turn. A dropped connection is reopened once and retried."""

    def __init__(self, url: str, timeout_s: float) -> None:
        parts = urllib.parse.urlsplit(url)
        self.https = parts.scheme == "https"
        self.host = parts.netloc
        self.base = parts.path.rstrip("/")
        self.timeout_s = timeout_s
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _connect(self) -> http.client.HTTPConnection:
        kind = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return kind(self.host, timeout=self.timeout_s)

    def request(self, method: str, path: str, body: bytes | None, headers: dict) -> bytes:
        with self._lock:
            for attempt in (1, 2):
                if self._conn is None:
                    self._conn = self._connect()
                try:
                    self._conn.request(method, self.base + path, body=body, headers=headers)
                    response = self._conn.getresponse()
                    data = response.read()
                except (http.client.HTTPException, OSError) as error:
                    self._conn.close()
                    self._conn = None
                    if attempt == 2:
                        raise OSError(f"worker connection failed: {error}") from error
                    continue
                if response.status != 200:
                    # Includes Modal's 303 for requests over 150 s (a cold worker).
                    raise OSError(f"worker answered HTTP {response.status}")
                return data
        raise OSError("unreachable")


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
        self._http = KeepAlive(self.url, timeout_s)

    def _call(self, path: str, body: dict | None = None) -> dict:
        data = self._http.request(
            "POST" if body is not None else "GET",
            path,
            json.dumps(body).encode() if body is not None else None,
            {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        return json.loads(data)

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
            "audio_b64": base64.b64encode(compact_for_upload(wav)).decode(),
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

    def turn(
        self,
        wav: bytes,
        domain: Domain,
        question: str,
        agents: tuple[str, ...],
        state: CallState,
        writer: AgentWriter,
    ) -> dict:
        """The whole turn in one request to the GPU worker (decision, reply wording and
        speech), so a remote worker costs one network round trip per turn, not two. If the
        worker fails, the turn runs on this machine."""
        body = {
            "audio_b64": base64.b64encode(compact_for_upload(wav)).decode(),
            "domain": domain.value,
            "agent_question": question,
            "agents": list(agents),
            "situation": state.situation.id,
            "step": state.step,
            "clarify_count": state.clarify_count,
            "max_clarify": state.max_clarify,
            "history": [{"role": t.role, "text": t.text} for t in state.history],
        }
        start = time.perf_counter()
        try:
            reply = self._call("/turn", body)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            self.last_error = str(error)
            result = self.fallback.turn(wav, domain, question, agents, state, writer)
            result["analysis"]["served_by"] = "local-fallback"
            return result
        self.last_error = None
        analysis = reply["analysis"]
        analysis["served_by"] = "remote"
        analysis["latency_ms"]["round_trip"] = round((time.perf_counter() - start) * 1000)
        audio = reply.get("audio_b64")
        return {
            "analysis": analysis,
            "plan": reply["plan"],
            "audio": base64.b64decode(audio) if audio else None,
        }
