"""Lexical path: Faster-Whisper speech recognition."""

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transcript:
    text: str
    confidence: float | None
    latency_ms: int
    model: str


class WhisperASR:
    """Wraps faster-whisper. Use large-v3 on a GPU; small.en or tiny.en on a CPU for development."""

    def __init__(
        self,
        model: str = "large-v3",
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 5,
        language: str = "en",
    ) -> None:
        from faster_whisper import WhisperModel

        self.model_name = model
        self.beam_size = beam_size
        self.language = language
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray) -> Transcript:
        start = time.perf_counter()
        segments, _ = self._model.transcribe(
            audio, language=self.language, beam_size=self.beam_size, vad_filter=False
        )
        segments = list(segments)  # transcription runs lazily until consumed
        text = " ".join(segment.text.strip() for segment in segments).strip()
        confidence = (
            math.exp(sum(s.avg_logprob for s in segments) / len(segments)) if segments else None
        )
        latency = int(round((time.perf_counter() - start) * 1000))
        return Transcript(
            text=text, confidence=confidence, latency_ms=latency, model=self.model_name
        )
