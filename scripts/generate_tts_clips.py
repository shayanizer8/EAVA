"""Generate the real-audio test clips with ElevenLabs (one clip per test pair and tone).

Always run with --dry-run first: it lists the clips and the character cost without calling
the API. Existing clips are never regenerated, so reruns only spend credits on missing ones.
"""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from research.audio.tts import (
    ElevenLabs,
    assign_voices,
    clips_from_dataset,
    file_sha256,
    read_manifest,
    tone_request,
    tts_text,
    write_manifest,
)
from services.perception.audio import save_audio
from shared.contracts import Split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--split", default="test", choices=[s.value for s in Split])
    parser.add_argument("--config", type=Path, default=Path("configs/tts_elevenlabs.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/audio_tts"))
    parser.add_argument("--limit", type=int, help="only generate the first N missing clips")
    parser.add_argument("--dry-run", action="store_true", help="show clips and cost; no API calls")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = args.out_dir / "manifest.csv"
    clips = clips_from_dataset(args.data, Split(args.split))
    previous = (
        {c.clip_id: c for c in read_manifest(manifest_path)} if manifest_path.exists() else {}
    )
    for clip in clips:
        clip.path = (args.out_dir / f"{clip.clip_id}.wav").as_posix()
        clip.characters = len(tts_text(clip, config["tone_tags"]))
        if clip.clip_id in previous:  # keep the voice a clip was generated with
            clip.voice_id = previous[clip.clip_id].voice_id
            clip.voice_name = previous[clip.clip_id].voice_name
        if Path(clip.path).exists():
            clip.sha256 = file_sha256(Path(clip.path))

    missing = [c for c in clips if not Path(c.path).exists()]
    todo = missing[: args.limit] if args.limit else missing
    cost = sum(c.characters for c in todo)
    pairs = len(clips) // 2
    print(f"{len(clips)} clips in the {args.split} split ({pairs} pairs); {len(missing)} missing.")
    print(
        f"This run would generate {len(todo)} clips = {cost:,} characters (about {cost:,} credits)."
    )
    print(f"Example text: {tts_text(todo[0], config['tone_tags']) if todo else '(none)'}")
    if args.dry_run or not todo:
        return 0
    if not args.yes and input("Generate now? [y/N] ").strip().lower() != "y":
        print("Cancelled; nothing was generated.")
        return 0

    load_dotenv()
    client = ElevenLabs(os.environ.get("ELEVENLABS_API_KEY", ""))
    unvoiced = [c for c in clips if not c.voice_id]
    if unvoiced:
        voices = client.premade_voices(config["voices"])
        print("Voices: " + ", ".join(v["name"] for v in voices))
        assign_voices(unvoiced, voices)

    for number, clip in enumerate(todo, start=1):
        text, context, settings = tone_request(clip, config)
        audio = client.synthesize(text, clip.voice_id, config, context, settings)
        save_audio(clip.path, audio)
        print(
            f"[{number}/{len(todo)}] {clip.clip_id} ({clip.voice_name}, {len(audio) / 16000:.1f}s)"
        )
        clip.sha256 = file_sha256(Path(clip.path))
        write_manifest(manifest_path, clips)  # saved after every clip, so a crash loses nothing
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
