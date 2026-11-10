"""Speak the agent's replies with Kokoro-82M (Apache-2.0), an open TTS model that runs on a
GPU or a laptop CPU. If Kokoro is not installed or fails, synthesize() returns None and the
browser speaks the reply with its built-in voice instead."""

import io
import threading

import numpy as np
import soundfile as sf

KOKORO_RATE = 24_000


class Speaker:
    def __init__(self, voice: str = "af_heart", enabled: bool = True) -> None:
        self.voice, self.enabled = voice, enabled
        self._pipeline = None
        self._lock = threading.Lock()
        self.error: str | None = None

    def _load(self):
        if self._pipeline is None and self.enabled and self.error is None:
            try:
                from kokoro import KPipeline  # noqa: PLC0415 - optional dependency

                self._pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
            except Exception as error:  # noqa: BLE001 - any failure falls back to the browser
                self.error = f"Kokoro unavailable: {error}"
        return self._pipeline

    def synthesize(self, text: str) -> bytes | None:
        """Return a 24 kHz mono WAV of the text, or None if TTS is unavailable."""
        with self._lock:
            pipeline = self._load()
            if pipeline is None:
                return None
            try:
                chunks = [np.asarray(audio) for _, _, audio in pipeline(text, voice=self.voice)]
            except Exception as error:  # noqa: BLE001
                self.error = f"Kokoro failed: {error}"
                return None
        if not chunks:
            return None
        buffer = io.BytesIO()
        sf.write(buffer, np.concatenate(chunks), KOKORO_RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()
