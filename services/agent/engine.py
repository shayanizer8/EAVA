"""The model side of one caller turn: perception (ASR and SER in parallel), fusion, and the
policy decisions, plus reply speech. Runs in the API process on a laptop, or on a GPU worker
(services/gpu/modal_app.py) that returns the same JSON."""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from services.agent.speech import Speaker
from services.perception.pipeline import Perceiver
from services.policy.runtime import PairedPolicy, build_context
from shared.contracts import Domain

AGENTS = ("emotion", "baseline")


def device_name(device: str) -> str:
    """A readable name for where the models run, e.g. "NVIDIA L4" or "CPU"."""
    if device.startswith("cuda"):
        import torch  # noqa: PLC0415 - already loaded by the policy

        return torch.cuda.get_device_name(0)
    return "CPU"


@dataclass(frozen=True)
class EngineSettings:
    perception_config: Path
    emotion_run: Path
    baseline_run: Path
    asr_model: str | None = None  # overrides configs/perception.yaml, e.g. small.en on a CPU
    tts_voice: str = "af_heart"
    tts_enabled: bool = True


class Engine:
    def __init__(self, settings: EngineSettings) -> None:
        self.perceiver = Perceiver.from_config(
            settings.perception_config, asr_model=settings.asr_model
        )
        self.policy = PairedPolicy(settings.emotion_run, settings.baseline_run)
        self.speaker = Speaker(settings.tts_voice, settings.tts_enabled)
        self.device = str(self.policy.device)

    def info(self) -> dict:
        return {
            "device": self.device,
            "device_name": device_name(self.device),
            "asr": self.perceiver.asr.model_name,
            "ser": self.perceiver.ser.model_name if self.perceiver.ser else None,
            "policy": self.policy.config.base_model,
            "tts": None if self.speaker.error else f"kokoro:{self.speaker.voice}",
        }

    def warm_up(self) -> None:
        """Run one silent turn so the first real turn isn't slowed by lazy initialization."""
        silence = np.zeros(16_000, dtype=np.float32)
        self.analyze(silence, Domain.WELFARE_CHECK, "How are you?", AGENTS)
        # Kokoro loads lazily (and fetches its English pack); do it now, not on the first reply.
        self.speak("Hello.")

    def analyze(
        self, audio: np.ndarray, domain: Domain, agent_question: str, agents=AGENTS
    ) -> dict:
        start = time.perf_counter()
        perception = self.perceiver.perceive(audio)
        perceived = time.perf_counter()
        context = build_context(perception.result, domain, [f"Agent: {agent_question}"])
        fused = time.perf_counter()
        decisions, policy_ms = {}, {}
        for agent in agents:
            t0 = time.perf_counter()
            decision = self.policy.decide(agent, [context])[0]
            policy_ms[agent] = round((time.perf_counter() - t0) * 1000)
            decisions[agent] = {
                "action": decision.action.value,
                "probs": {a.value: p for a, p in (decision.action_probs or {}).items()},
            }
        result = perception.result
        latency = {
            "asr": result.asr_latency_ms,
            "ser": result.ser_latency_ms,
            "perception": round((perceived - start) * 1000),
            "fusion": round((fused - perceived) * 1000, 1),
            "policy": policy_ms,
        }
        # Turn latency as the report defines it: perception + fusion + the acting policy.
        acting = "emotion" if "emotion" in agents else agents[0]
        latency["decision_total"] = round(
            latency["perception"] + latency["fusion"] + policy_ms[acting]
        )
        return {
            "transcript": result.transcript,
            "emotion": result.emotion.model_dump() if result.emotion else None,
            "top_tone": result.top_label.value if result.top_label else None,
            "ser_confidence": result.ser_confidence,
            "degraded": perception.degraded,
            "ser_error": perception.ser_error,
            "quality": result.quality_flags.model_dump() if result.quality_flags else None,
            "decisions": decisions,
            "latency_ms": latency,
        }

    def speak(self, text: str) -> bytes | None:
        return self.speaker.synthesize(text)
