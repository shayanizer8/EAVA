"""Build the real-audio clip list from a dataset split and synthesize it with ElevenLabs."""

import csv
import hashlib
import io
import json
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import soundfile as sf

from research.policy.model import load_examples
from services.perception.audio import SAMPLE_RATE
from shared.contracts import Split, Tone

API = "https://api.elevenlabs.io"


@dataclass
class Clip:
    """One audio clip: a scenario pair spoken in one tone."""

    clip_id: str
    pair_id: str
    scenario_family_id: str
    domain: str
    risk_tier: str
    agent_prompt: str
    transcript: str
    tone: str
    gold_action: str
    rationale_code: str
    voice_id: str = ""
    voice_name: str = ""
    path: str = ""
    sha256: str = ""
    characters: int = 0


MANIFEST_COLUMNS = [item.name for item in fields(Clip)]


def clips_from_dataset(data_path: str | Path, split: Split) -> list[Clip]:
    """One calm clip and one other-tone clip per pair in the split, with gold actions."""
    clips: dict[str, Clip] = {}
    for example in load_examples(data_path):
        if example.split != split or example.true_tone is None:
            continue
        clip_id = f"{example.pair_id}-{example.true_tone.value.lower()}"
        if clip_id in clips:
            continue
        clips[clip_id] = Clip(
            clip_id=clip_id,
            pair_id=example.pair_id,
            scenario_family_id=example.scenario_family_id,
            domain=example.context.domain.value,
            risk_tier=example.risk_tier.value,
            agent_prompt=example.context.preceding_turns[0].removeprefix("Agent: "),
            transcript=example.context.transcript,
            tone=example.true_tone.value,
            gold_action=example.action.value,
            rationale_code=example.rationale_code.value,
        )
    return sorted(clips.values(), key=lambda c: (c.pair_id, c.tone != Tone.CALM.value))


def tts_text(clip: Clip, tone_tags: dict[str, str]) -> str:
    return f"{tone_tags[clip.tone]} {clip.transcript}".strip()


def tone_request(clip: Clip, config: dict) -> tuple[str, str | None, dict]:
    """Text, unspoken context, and voice settings for a clip's tone.

    configs may set tone_context (previous_text) and tone_stability per tone; both
    change only how the sentence is delivered, never its words.
    """
    context = (config.get("tone_context") or {}).get(clip.tone)
    settings = dict(config["voice_settings"])
    stability = (config.get("tone_stability") or {}).get(clip.tone)
    if stability is not None:
        settings["stability"] = stability
    return tts_text(clip, config["tone_tags"]), context, settings


def assign_voices(clips: list[Clip], voices: list[dict[str, str]]) -> None:
    """Give every clip of a scenario family the same voice, spread families across voices."""
    for clip in clips:
        index = zlib.crc32(clip.scenario_family_id.encode()) % len(voices)
        clip.voice_id, clip.voice_name = voices[index]["voice_id"], voices[index]["name"]


class ElevenLabs:
    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is empty; add it to .env")
        self.api_key = api_key

    def _request(self, method: str, url: str, body: dict | None = None) -> bytes:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("xi-api-key", self.api_key)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(f"ElevenLabs {error.code}: {detail}") from error

    def premade_voices(self, count: int) -> list[dict[str, str]]:
        """Pick `count` premade voices, alternating female and male, in a stable order."""
        raw = self._request("GET", f"{API}/v2/voices?category=premade&page_size=100")
        voices = sorted(json.loads(raw)["voices"], key=lambda v: v["name"])
        by_gender: dict[str, list[dict]] = {"female": [], "male": []}
        for voice in voices:
            gender = (voice.get("labels") or {}).get("gender", "").lower()
            if gender in by_gender:
                by_gender[gender].append(voice)
        chosen: list[dict[str, str]] = []
        for i in range(count):
            pool = by_gender["female" if i % 2 == 0 else "male"] or voices
            pick = pool[(i // 2) % len(pool)]
            chosen.append({"voice_id": pick["voice_id"], "name": pick["name"]})
        return chosen

    def synthesize(
        self,
        text: str,
        voice_id: str,
        config: dict,
        previous_text: str | None = None,
        voice_settings: dict | None = None,
    ) -> np.ndarray:
        """previous_text is unspoken context that steers delivery; the spoken words stay fixed."""
        url = f"{API}/v1/text-to-speech/{voice_id}?output_format={config['output_format']}"
        body = {
            "text": text,
            "model_id": config["model_id"],
            "voice_settings": voice_settings or config["voice_settings"],
        }
        if previous_text:
            body["previous_text"] = previous_text
        return decode_audio(self._request("POST", url, body), config["output_format"])


def decode_audio(payload: bytes, output_format: str) -> np.ndarray:
    """Accept a WAV/MP3 container or raw little-endian 16-bit mono PCM."""
    if payload[:4] == b"RIFF" or payload[:3] == b"ID3" or payload[:2] == b"\xff\xfb":
        audio, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != SAMPLE_RATE:
            import librosa

            audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
        return audio.astype(np.float32)
    if not output_format.startswith("pcm_"):
        raise ValueError(f"unrecognized audio payload for {output_format}")
    rate = int(output_format.split("_")[1])
    audio = np.frombuffer(payload[: len(payload) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
    if rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return audio


def write_manifest(path: Path, clips: list[Clip]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(clip) for clip in clips)


def read_manifest(path: str | Path) -> list[Clip]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [Clip(**(row | {"characters": int(row["characters"] or 0)})) for row in rows]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
