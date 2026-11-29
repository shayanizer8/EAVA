"""Audio loading and simple quality measurements. Project audio is 16 kHz mono float32."""

import io
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf

from shared.contracts import QualityFlags

SAMPLE_RATE = 16_000
FRAME_MS = 30


def load_audio(path: str | Path | BinaryIO) -> np.ndarray:
    """Read any soundfile-supported file (path or file object) as 16 kHz mono float32."""
    source = path if hasattr(path, "read") else str(path)
    data, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(mono, dtype=np.float32)


def compact_for_upload(data: bytes) -> bytes:
    """Any supported audio file as 16 kHz mono FLAC: what the models use, losslessly, in a
    fraction of a browser recording's size (often 48 kHz WAV)."""
    buffer = io.BytesIO()
    sf.write(buffer, load_audio(io.BytesIO(data)), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def save_audio(path: str | Path, audio: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")


def quality_flags(audio: np.ndarray) -> QualityFlags:
    """Duration, clipping, and an energy-based estimate of how much of the clip is speech."""
    duration_ms = int(round(len(audio) * 1000 / SAMPLE_RATE))
    clipping = bool(np.mean(np.abs(audio) >= 0.999) > 0.001) if len(audio) else False
    frame = SAMPLE_RATE * FRAME_MS // 1000
    frames = len(audio) // frame
    if frames == 0:
        return QualityFlags(duration_ms=duration_ms, clipping=clipping, speech_probability=0.0)
    rms = np.sqrt(np.mean(audio[: frames * frame].reshape(frames, frame) ** 2, axis=1))
    threshold = max(0.01, 0.1 * float(np.max(rms)))
    speech = float(np.mean(rms > threshold))
    return QualityFlags(duration_ms=duration_ms, clipping=clipping, speech_probability=speech)
