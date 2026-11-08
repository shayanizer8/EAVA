"""Compare emotional TTS providers on one scenario pair before generating all clips.

Renders the pair's calm and emotional versions with each provider and voice (same words),
saves them to data/audio_tts/bakeoff/, and prints what the SER model hears in each.
Providers whose key is missing in .env are skipped.
"""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from research.audio.providers import FishAudioTTS, GeminiTTS
from research.audio.tts import clips_from_dataset
from services.perception.audio import load_audio, save_audio
from services.perception.ser import HFEmotionRecognizer, LabelMap
from shared.contracts import Split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_id", nargs="?", default="SH023")
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/tts_providers.yaml"))
    parser.add_argument("--perception", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/audio_tts/bakeoff"))
    args = parser.parse_args()

    load_dotenv()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clips = [c for c in clips_from_dataset(args.data, Split.TEST) if c.pair_id == args.pair_id]
    if len(clips) != 2:
        print(f"{args.pair_id} is not a test-split pair")
        return 1
    print(f"Pair {args.pair_id}: '{clips[0].transcript}' ({clips[1].tone})")

    jobs = []  # (label, synthesize function)
    if os.environ.get("GEMINI_API_KEY"):
        gemini = GeminiTTS(os.environ["GEMINI_API_KEY"], config["gemini"])
        for voice in config["gemini"]["bakeoff_voices"]:
            jobs.append(
                (f"gemini-{voice}", lambda t, tone, v=voice, g=gemini: g.synthesize(t, tone, v))
            )
    else:
        print("GEMINI_API_KEY missing: skipping Gemini")
    if os.environ.get("FISH_AUDIO_API_KEY"):
        fish = FishAudioTTS(os.environ["FISH_AUDIO_API_KEY"], config["fish"])
        for voice in fish.voices(config["fish"]["bakeoff_voices"]):
            safe = "".join(ch for ch in voice["title"] if ch.isalnum())[:20] or voice["id"][:8]
            print(f"Fish voice: {voice['title']} ({voice['id']})")
            jobs.append(
                (f"fish-{safe}", lambda t, tone, v=voice["id"], f=fish: f.synthesize(t, tone, v))
            )
    else:
        print("FISH_AUDIO_API_KEY missing: skipping Fish Audio")

    files = []
    for label, synthesize in jobs:
        for clip in clips:
            path = args.out / f"{label}-{clip.clip_id}.wav"
            if not path.exists():
                try:
                    save_audio(path, synthesize(clip.transcript, clip.tone))
                except Exception as error:  # noqa: BLE001 - report and continue with others
                    print(f"  {label} {clip.tone}: FAILED {error}")
                    continue
            files.append((label, clip.tone, path))
            print(f"  {label} {clip.tone}: {path.as_posix()}")
    previous = Path("data/audio_tts")  # earlier ElevenLabs clips, if present
    for clip in clips:
        if (previous / f"{clip.clip_id}.wav").exists():
            files.append(("elevenlabs-v3", clip.tone, previous / f"{clip.clip_id}.wav"))

    ser_cfg = yaml.safe_load(args.perception.read_text(encoding="utf-8"))["ser"]
    ser = HFEmotionRecognizer(
        ser_cfg["model"], LabelMap(ser_cfg["label_map"], ser_cfg["label_map_version"])
    )
    target = clips[1].tone.lower()
    print(f"\n{'source':<28}{'intended':>10}{'SER hears':>11}{target:>10}{'calm':>8}")
    for label, tone, path in files:
        reading = ser.predict(load_audio(path))
        s = reading.scores
        print(
            f"{label:<28}{tone:>10}{reading.top_label.value:>11}"
            f"{getattr(s, target):>10.2f}{s.calm:>8.2f}"
        )
    print(f"\nListen to the files in {args.out.as_posix()} and compare calm vs {clips[1].tone}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
