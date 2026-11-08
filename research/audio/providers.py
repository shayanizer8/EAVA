"""Gemini TTS: synthesize(text, tone, voice) -> 16 kHz audio.

The sentence is sent verbatim; the emotion is carried only by Gemini's unspoken
speech_metadata.style field, so both clips of a pair contain exactly the same words.
"""

import base64
import json
import urllib.error
import urllib.request

import numpy as np

from research.audio.tts import decode_audio

API = "https://generativelanguage.googleapis.com/v1beta"


class GeminiTTS:
    def __init__(self, api_key: str, config: dict) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is empty; add it to .env")
        self.key, self.config = api_key, config

    def synthesize(self, text: str, tone: str, voice: str) -> np.ndarray:
        part = {"text": text, "speech_metadata": {"style": self.config["styles"][tone]}}
        body = {
            "contents": [{"role": "user", "parts": [part]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"voice": voice}},
            },
        }
        url = f"{API}/models/{self.config['model']}:generateContent"
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
        request.add_header("x-goog-api-key", self.key)
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:2000]
            raise RuntimeError(f"Gemini TTS {error.code}: {detail}") from error
        inline = data["candidates"][0]["content"]["parts"][0]["inlineData"]
        return decode_audio(base64.b64decode(inline["data"]), "pcm_24000")
