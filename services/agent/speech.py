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
        """Return the text spoken (24 kHz mono MP3, or WAV), or None if TTS is unavailable."""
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
        return encode_speech(np.concatenate(chunks))


def encode_speech(audio: np.ndarray, rate: int = KOKORO_RATE) -> bytes:
    """MP3 (about a tenth of a WAV, so it travels quickly from a remote GPU), or WAV if this
    libsndfile build cannot write MP3."""
    buffer = io.BytesIO()
    try:
        # 0.7 is speech quality at roughly 35 kbit/s (about 40% smaller than the default).
        sf.write(
            buffer, audio, rate, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.7
        )
    except (sf.LibsndfileError, ValueError, TypeError):
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def audio_mime(data: bytes | None) -> str | None:
    """The media type of encoded speech, for the browser's audio player."""
    if not data:
        return None
    return "audio/wav" if data[:4] == b"RIFF" else "audio/mpeg"
