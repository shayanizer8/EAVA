"""Emotional TTS providers behind one interface: synthesize(text, tone, voice) -> 16 kHz audio.

Every provider receives the sentence verbatim; emotion is carried only by a delivery
control the provider documents (Gemini: unspoken speech_metadata.style; Fish Audio:
bracket emotion tags; ElevenLabs: bracket audio tags).
"""

import base64
import json
import urllib.error
import urllib.request

import numpy as np

from research.audio.tts import decode_audio


def _post(url: str, headers: dict[str, str], body: dict, timeout: int = 180) -> bytes:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    for key, value in headers.items():
        request.add_header(key, value)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"{url.split('/')[2]} {error.code}: {detail}") from error


def _get(url: str, headers: dict[str, str]) -> dict:
    request = urllib.request.Request(url, method="GET")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"{url.split('/')[2]} {error.code}: {detail}") from error


class GeminiTTS:
    """Google Gemini TTS: style goes in speech_metadata.style and is never spoken."""

    def __init__(self, api_key: str, config: dict) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is empty; add it to .env")
        self.key, self.config = api_key, config
        self.base = "https://generativelanguage.googleapis.com/v1beta"

    def voices(self, gender: str) -> list[str]:
        data = _get(
            f"{self.base}/voices?type=prebuilt&gender={gender}", {"x-goog-api-key": self.key}
        )
        return [v.get("name", "").split("/")[-1] for v in data.get("voices", [])]

    def synthesize(self, text: str, tone: str, voice: str) -> np.ndarray:
        part = {"text": text, "speech_metadata": {"style": self.config["styles"][tone]}}
        body = {
            "contents": [{"role": "user", "parts": [part]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"voice": voice}},
            },
        }
        url = f"{self.base}/models/{self.config['model']}:generateContent"
        data = json.loads(_post(url, {"x-goog-api-key": self.key}, body))
        inline = data["candidates"][0]["content"]["parts"][0]["inlineData"]
        return decode_audio(base64.b64decode(inline["data"]), "pcm_24000")


class FishAudioTTS:
    """Fish Audio S2: bracket emotion tags at the start of the sentence."""

    def __init__(self, api_key: str, config: dict) -> None:
        if not api_key:
            raise ValueError("FISH_AUDIO_API_KEY is empty; add it to .env")
        self.key, self.config = api_key, config

    def voices(self, count: int = 10) -> list[dict[str, str]]:
        data = _get(
            f"https://api.fish.audio/model?language=en&sort_by=score&page_size={count}",
            {"Authorization": f"Bearer {self.key}"},
        )
        return [{"id": m["_id"], "title": m.get("title", "")} for m in data.get("items", [])]

    def synthesize(self, text: str, tone: str, voice: str) -> np.ndarray:
        body = {
            "text": f"{self.config['tags'][tone]} {text}",
            "reference_id": voice,
            "format": "wav",
            "sample_rate": 16000,
            "language": "en",
            "temperature": self.config.get("temperature", 0.7),
        }
        headers = {"Authorization": f"Bearer {self.key}", "model": self.config["model"]}
        return decode_audio(_post("https://api.fish.audio/v1/tts", headers, body), "pcm_16000")
