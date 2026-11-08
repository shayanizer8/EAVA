"""Generate the real-audio test clips (one clip per test pair and tone).

Default provider is Gemini TTS (won the bake-off): the sentence is sent verbatim and the
emotion goes in the unspoken style field. Run with --dry-run first. Existing clips are
never regenerated, so reruns only fill in missing ones; the manifest is saved after
every clip.
"""

import argparse
import os
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from research.audio.providers import GeminiTTS
from research.audio.tts import (
    ElevenLabs,
    assign_voices,
    clips_from_dataset,
    file_sha256,
    read_manifest,
    tone_request,
    write_manifest,
)
from services.perception.audio import save_audio
from shared.contracts import Split

DEFAULTS = {
    "gemini": (Path("configs/tts_providers.yaml"), Path("data/audio_gemini")),
    "elevenlabs": (Path("configs/tts_elevenlabs.yaml"), Path("data/audio_tts")),
}


class DailyQuotaExceeded(RuntimeError):
    pass


def with_retries(call, attempts: int = 6):
    """Retry per-minute rate limits, overloads, and timeouts with growing waits (30s, 60s,
    ...). A per-day quota cannot be waited out in a run, so it stops immediately."""
    for attempt in range(attempts):
        try:
            return call()
        except (RuntimeError, TimeoutError, OSError) as error:
            text = str(error)
            if "PerDay" in text or "per day" in text.lower():
                raise DailyQuotaExceeded(
                    "Daily request quota reached. Finished clips are saved; rerun after the "
                    "quota resets, or enable billing on the API project."
                ) from error
            transient = isinstance(error, (TimeoutError, OSError)) or any(
                code in text for code in (" 429", " 500", " 503")
            )
            if not transient or attempt == attempts - 1:
                raise
            wait = 30 * (attempt + 1)
            print(f"  busy or rate-limited ({text[:80]!r}); waiting {wait}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="gemini", choices=sorted(DEFAULTS))
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--split", default="test", choices=[s.value for s in Split])
    parser.add_argument("--config", type=Path, help="provider config (default per provider)")
    parser.add_argument("--out-dir", type=Path, help="clip folder (default per provider)")
    parser.add_argument("--limit", type=int, help="only generate the first N missing clips")
    parser.add_argument("--dry-run", action="store_true", help="list clips; no API calls")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()

    config_path, out_dir = DEFAULTS[args.provider]
    config_path, out_dir = args.config or config_path, args.out_dir or out_dir
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest_path = out_dir / "manifest.csv"
    clips = clips_from_dataset(args.data, Split(args.split))
    previous = (
        {c.clip_id: c for c in read_manifest(manifest_path)} if manifest_path.exists() else {}
    )
    for clip in clips:
        clip.path = (out_dir / f"{clip.clip_id}.wav").as_posix()
        clip.characters = len(clip.transcript)
        if clip.clip_id in previous:  # keep the voice a clip was generated with
            clip.voice_id = previous[clip.clip_id].voice_id
            clip.voice_name = previous[clip.clip_id].voice_name
        if Path(clip.path).exists():
            clip.sha256 = file_sha256(Path(clip.path))

    missing = [c for c in clips if not Path(c.path).exists()]
    todo = missing[: args.limit] if args.limit else missing
    pairs = len(clips) // 2
    print(f"{args.provider}: {len(clips)} clips in the {args.split} split ({pairs} pairs).")
    print(f"{len(missing)} missing; this run would generate {len(todo)}.")
    if args.dry_run or not todo:
        return 0
    if not args.yes and input("Generate now? [y/N] ").strip().lower() != "y":
        print("Cancelled; nothing was generated.")
        return 0

    load_dotenv(".env")
    if args.provider == "gemini":
        settings = config["gemini"]
        client = GeminiTTS(os.environ.get("GEMINI_API_KEY", ""), settings)
        voices = [{"voice_id": v, "name": v} for v in settings["voices"]]

        def synthesize(clip):
            return client.synthesize(clip.transcript, clip.tone, clip.voice_id)
    else:
        client = ElevenLabs(os.environ.get("ELEVENLABS_API_KEY", ""))
        voices = client.premade_voices(config["voices"])

        def synthesize(clip):
            text, context, voice_settings = tone_request(clip, config)
            return client.synthesize(text, clip.voice_id, config, context, voice_settings)

    unvoiced = [c for c in clips if not c.voice_id]
    if unvoiced:
        print("Voices: " + ", ".join(v["name"] for v in voices))
        assign_voices(unvoiced, voices)

    for number, clip in enumerate(todo, start=1):
        try:
            audio = with_retries(lambda clip=clip: synthesize(clip))
        except DailyQuotaExceeded as error:
            print(f"Stopped after {number - 1} new clips: {error}")
            return 1
        save_audio(clip.path, audio)
        seconds = len(audio) / 16000
        print(f"[{number}/{len(todo)}] {clip.clip_id} ({clip.voice_name}, {seconds:.1f}s)")
        clip.sha256 = file_sha256(Path(clip.path))
        write_manifest(manifest_path, clips)
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
