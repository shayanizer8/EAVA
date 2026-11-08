"""Quality-check generated clips before evaluation, using ASR only.

Flags clips whose spoken words differ from the scripted sentence (lexical control). It
never uses the SER model: rejecting clips because SER "misheard" them would bias the
evaluation in SER's favour. Writes a listening sheet (qc.csv) with a blank column for a
human to mark clips whose delivery sounds wrong; delete a bad clip's .wav and rerun
generate_tts_clips.py to regenerate it.
"""

import argparse
import csv
from pathlib import Path

from research.audio.tts import read_manifest
from research.audio.wer import word_error_rate
from services.perception.asr import WhisperASR
from services.perception.audio import load_audio, quality_flags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/audio_gemini/manifest.csv"))
    parser.add_argument("--asr-model", default="small.en", help="Whisper size for the check")
    args = parser.parse_args()

    clips = [c for c in read_manifest(args.manifest) if Path(c.path).exists()]
    asr = WhisperASR(model=args.asr_model)
    rows, flagged = [], 0
    for clip in clips:
        audio = load_audio(clip.path)
        heard = asr.transcribe(audio).text
        wer = word_error_rate(clip.transcript, heard)
        quality = quality_flags(audio)
        problems = []
        if wer > 0:
            problems.append(f"words differ (WER {wer:.2f})")
        if quality.clipping:
            problems.append("clipping")
        if quality.duration_ms < 800:
            problems.append("too short")
        flagged += bool(problems)
        rows.append(
            {
                "clip_id": clip.clip_id,
                "voice": clip.voice_name,
                "intended_tone": clip.tone,
                "scripted": clip.transcript,
                "heard": heard,
                "wer": f"{wer:.2f}",
                "seconds": f"{quality.duration_ms / 1000:.1f}",
                "auto_flags": "; ".join(problems),
                "sounds_right (y/n)": "",
                "notes": "",
            }
        )
        if problems:
            print(f"FLAG {clip.clip_id}: {'; '.join(problems)} | heard: {heard}")
    sheet = args.manifest.parent / "qc.csv"
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(clips)} clips checked, {flagged} flagged. Listening sheet: {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
