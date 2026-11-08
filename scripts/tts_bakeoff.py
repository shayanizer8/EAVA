"""Audition Gemini voices and styles on one scenario pair before generating all clips.

Renders the pair's calm and emotional versions with each bake-off voice (same words), saves
them to data/audio_gemini/bakeoff/, and prints what the SER model hears in each. Used to
choose Gemini over ElevenLabs v3 and Fish Audio S2, whose fear clips sounded calm.
"""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from research.audio.providers import GeminiTTS
from research.audio.tts import clips_from_dataset
from services.perception.audio import load_audio, save_audio
from services.perception.ser import HFEmotionRecognizer, LabelMap
from shared.contracts import Split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_id", nargs="?", default="SH023")
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/tts_gemini.yaml"))
    parser.add_argument("--perception", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/audio_gemini/bakeoff"))
    args = parser.parse_args()

    load_dotenv(".env")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clips = [c for c in clips_from_dataset(args.data, Split.TEST) if c.pair_id == args.pair_id]
    if len(clips) != 2:
        print(f"{args.pair_id} is not a test-split pair")
        return 1
    print(f"Pair {args.pair_id}: '{clips[0].transcript}' ({clips[1].tone})")

    gemini = GeminiTTS(os.environ.get("GEMINI_API_KEY", ""), config)
    jobs = [
        (f"gemini-{voice}", lambda t, tone, v=voice: gemini.synthesize(t, tone, v))
        for voice in config["bakeoff_voices"]
    ]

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
