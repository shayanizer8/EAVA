"""Audition delivery variants for one clip before generating the whole set.

Generates each variant in configs/tts_preview.yaml for the clip's tone (same voice, same
words), saves them to data/audio_tts/preview/, and runs the SER model on each so you can
compare what you hear with what the emotion model hears.
"""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from research.audio.tts import ElevenLabs, read_manifest
from services.perception.audio import load_audio, save_audio
from services.perception.ser import HFEmotionRecognizer, LabelMap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id", help="e.g. SH023-fear (must be in the manifest)")
    parser.add_argument("--manifest", type=Path, default=Path("data/audio_tts/manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/tts_elevenlabs.yaml"))
    parser.add_argument("--variants", type=Path, default=Path("configs/tts_preview.yaml"))
    parser.add_argument("--perception", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clips = {c.clip_id: c for c in read_manifest(args.manifest)}
    if args.clip_id not in clips:
        print(f"{args.clip_id} not in {args.manifest}; generate it first with --limit")
        return 1
    clip = clips[args.clip_id]
    variants = yaml.safe_load(args.variants.read_text(encoding="utf-8")).get(clip.tone, {})
    if not variants:
        print(f"No variants defined for tone {clip.tone}")
        return 1

    out = args.manifest.parent / "preview"
    todo = {n: v for n, v in variants.items() if not (out / f"{clip.clip_id}-{n}.wav").exists()}
    cost = sum(
        len(f"{v['tags']} {clip.transcript}") + len(v.get("context", "")) for v in todo.values()
    )
    print(f"{clip.clip_id}: '{clip.transcript}' ({clip.voice_name})")
    print(f"{len(todo)} new variants, about {cost} credits (context text may also be billed).")
    if todo and not args.yes and input("Generate? [y/N] ").strip().lower() != "y":
        return 0

    load_dotenv()
    client = ElevenLabs(os.environ.get("ELEVENLABS_API_KEY", ""))
    for name, variant in todo.items():
        settings = dict(config["voice_settings"]) | {"stability": variant["stability"]}
        audio = client.synthesize(
            f"{variant['tags']} {clip.transcript}",
            clip.voice_id,
            config,
            previous_text=variant.get("context"),
            voice_settings=settings,
        )
        save_audio(out / f"{clip.clip_id}-{name}.wav", audio)
        print(f"  saved {name}")

    ser_cfg = yaml.safe_load(args.perception.read_text(encoding="utf-8"))["ser"]
    ser = HFEmotionRecognizer(
        ser_cfg["model"], LabelMap(ser_cfg["label_map"], ser_cfg["label_map_version"])
    )
    calm = clip.clip_id.rsplit("-", 1)[0] + "-calm"
    rows = [("calm reference", Path(clips[calm].path))] if calm in clips else []
    rows.append(("original", Path(clip.path)))
    rows += [(name, out / f"{clip.clip_id}-{name}.wav") for name in variants]
    target = clip.tone.lower()
    print(f"\n{'variant':<18}{'SER hears':>11}{target + ' score':>16}{'calm score':>12}  file")
    for name, path in rows:
        if not path.exists():
            continue
        reading = ser.predict(load_audio(path))
        scores = reading.scores
        print(
            f"{name:<18}{reading.top_label.value:>11}{getattr(scores, target):>16.2f}"
            f"{scores.calm:>12.2f}  {path.as_posix()}"
        )
    print("\nListen to each file; pick the variant that sounds most clearly like the tone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
