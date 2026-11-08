"""Dual-path perception: ASR and SER run concurrently on the same committed utterance.

If SER fails or exceeds its timeout, the result carries no emotion evidence and the turn is
marked degraded; ASR failure is fatal for the turn.
"""

import concurrent.futures as futures
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from services.perception.asr import Transcript, WhisperASR
from services.perception.audio import quality_flags
from services.perception.ser import EmotionReading, HFEmotionRecognizer, LabelMap
from shared.contracts import PerceptionResult


@dataclass(frozen=True)
class Perception:
    result: PerceptionResult
    transcript: Transcript
    emotion: EmotionReading | None
    degraded: bool
    ser_error: str | None


class Perceiver:
    def __init__(
        self, asr: WhisperASR, ser: HFEmotionRecognizer | None, ser_timeout_s: float = 10.0
    ) -> None:
        self.asr = asr
        self.ser = ser
        self.ser_timeout_s = ser_timeout_s
        self._pool = futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="perception")

    @classmethod
    def from_config(cls, path: str | Path, asr_model: str | None = None) -> "Perceiver":
        """Build from configs/perception.yaml; asr_model overrides the Whisper size."""
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        asr_cfg, ser_cfg = config["asr"], config["ser"]
        asr = WhisperASR(
            model=asr_model or asr_cfg["model"],
            device=asr_cfg.get("device", "auto"),
            compute_type=asr_cfg.get("compute_type", "auto"),
            beam_size=asr_cfg.get("beam_size", 5),
        )
        ser = None
        if ser_cfg.get("enabled", True):
            label_map = LabelMap(ser_cfg["label_map"], ser_cfg["label_map_version"])
            ser = HFEmotionRecognizer(ser_cfg["model"], label_map, ser_cfg.get("device", "auto"))
        return cls(asr, ser, ser_cfg.get("timeout_s", 10.0))

    def perceive(self, audio: np.ndarray) -> Perception:
        asr_job = self._pool.submit(self.asr.transcribe, audio)
        ser_job = self._pool.submit(self.ser.predict, audio) if self.ser else None
        transcript = asr_job.result()
        reading, error = None, None
        if ser_job is not None:
            try:
                reading = ser_job.result(timeout=self.ser_timeout_s)
            except futures.TimeoutError:
                error = f"SER timed out after {self.ser_timeout_s}s"
            except Exception as exc:  # noqa: BLE001 - any SER failure degrades the turn
                error = f"SER failed: {exc}"
        else:
            error = "SER disabled"
        result = PerceptionResult(
            transcript=transcript.text,
            asr_latency_ms=transcript.latency_ms,
            emotion=reading.scores if reading else None,
            top_label=reading.top_label if reading else None,
            ser_confidence=reading.confidence if reading else None,
            ser_latency_ms=reading.latency_ms if reading else None,
            quality_flags=quality_flags(audio),
        )
        return Perception(result, transcript, reading, degraded=reading is None, ser_error=error)
