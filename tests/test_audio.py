"""Verify the real-audio pipeline pieces that need no model download or API key."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from research.audio.tts import (
    Clip,
    assign_voices,
    clips_from_dataset,
    decode_audio,
    read_manifest,
    tts_text,
    write_manifest,
)
from research.audio.wer import word_error_rate
from research.dataset import ExpansionConfig, expand_rows
from services.perception.audio import SAMPLE_RATE, load_audio, quality_flags, save_audio
from services.perception.ser import LabelMap, top_tone
from services.policy.runtime import build_context
from shared.contracts import EmotionScores, PerceptionResult, ScenarioRow, Tone

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def label_map() -> LabelMap:
    config = yaml.safe_load((ROOT / "configs" / "perception.yaml").read_text(encoding="utf-8"))
    return LabelMap(config["ser"]["label_map"], config["ser"]["label_map_version"])


def test_label_map_covers_ravdess_labels(label_map: LabelMap) -> None:
    labels = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
    label_map.check_covers(labels)
    with pytest.raises(ValueError, match="contempt"):
        label_map.check_covers(labels + ["contempt"])


def test_label_map_sums_native_scores(label_map: LabelMap) -> None:
    native = {
        "sad": 0.5,
        "angry": 0.1,
        "fearful": 0.2,
        "neutral": 0.1,
        "calm": 0.05,
        "disgust": 0.05,
    }
    scores = label_map.apply(native)
    assert scores.distress == pytest.approx(0.6)
    assert scores.fear == pytest.approx(0.2)
    assert scores.calm == pytest.approx(0.15)
    assert scores.sarcasm == pytest.approx(0.05)
    assert top_tone(scores) == (Tone.DISTRESS, pytest.approx(0.6))


def test_audio_round_trip_and_resample(tmp_path: Path) -> None:
    t = np.linspace(0, 1, 44_100, endpoint=False)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32) * 0.3
    path = tmp_path / "tone.wav"
    sf.write(path, stereo, 44_100)
    audio = load_audio(path)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == pytest.approx(SAMPLE_RATE, abs=5)
    save_audio(tmp_path / "copy.wav", audio)
    assert len(load_audio(tmp_path / "copy.wav")) == len(audio)


def test_quality_flags() -> None:
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert quality_flags(silence).speech_probability == 0.0
    loud = np.ones(SAMPLE_RATE, dtype=np.float32)
    flags = quality_flags(loud)
    assert flags.duration_ms == 1000 and flags.clipping is True


def test_decode_raw_pcm_and_wav() -> None:
    samples = (np.sin(np.linspace(0, 20, 1600)) * 10_000).astype("<i2")
    raw = decode_audio(samples.tobytes(), "pcm_16000")
    assert len(raw) == 1600 and raw.max() <= 1.0
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    assert np.allclose(decode_audio(buffer.getvalue(), "pcm_16000"), raw, atol=1e-4)


def make_dataset(tmp_path: Path) -> Path:
    rows = []
    for pair in range(1, 13):
        rows.append(
            ScenarioRow(
                pair_id=f"P{pair:03d}",
                scenario_family_id=f"F{pair // 3:02d}",
                domain="WelfareCheck",
                risk_tier="Medium",
                agent_prompt="How are you today?",
                sentence=f"I am fine, number {pair}.",
                other_tone="Fear",
                calm_action="Proceed",
                other_action="Clarify",
                rationale_code="insufficient_evidence",
            )
        )
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(e.model_dump_json() for e in expand_rows(rows, ExpansionConfig())),
        encoding="utf-8",
    )
    return path


def test_clips_from_dataset_two_per_pair(tmp_path: Path) -> None:
    clips = clips_from_dataset(make_dataset(tmp_path), "test")
    assert clips and len(clips) % 2 == 0
    by_pair: dict[str, list[Clip]] = {}
    for clip in clips:
        by_pair.setdefault(clip.pair_id, []).append(clip)
    for pair in by_pair.values():
        assert [c.tone for c in pair] == ["Calm", "Fear"]
        assert [c.gold_action for c in pair] == ["Proceed", "Clarify"]
        assert pair[0].transcript == pair[1].transcript
        assert pair[0].agent_prompt == "How are you today?"


def test_voices_shared_within_family_and_manifest_round_trip(tmp_path: Path) -> None:
    clips = clips_from_dataset(make_dataset(tmp_path), "train")
    voices = [{"voice_id": f"v{i}", "name": f"Voice {i}"} for i in range(4)]
    assign_voices(clips, voices)
    family_voices: dict[str, set[str]] = {}
    for clip in clips:
        family_voices.setdefault(clip.scenario_family_id, set()).add(clip.voice_id)
    assert all(len(v) == 1 for v in family_voices.values())
    write_manifest(tmp_path / "m.csv", clips)
    assert read_manifest(tmp_path / "m.csv") == clips


def test_tts_text_prepends_tag() -> None:
    clip = Clip(
        "P1-fear", "P1", "F1", "WelfareCheck", "Low", "Q?", "Hello there.", "Fear", "Clarify", "x"
    )
    assert tts_text(clip, {"Fear": "[scared]"}) == "[scared] Hello there."


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("Yes, I took them.", "yes i took them", 0.0),
        ("Yes, I took them.", "yes i took", 0.25),
        ("one two", "one three four", 1.0),
        ("Daughter-in-law", "daughter in law", 0.0),
    ],
)
def test_word_error_rate(reference: str, hypothesis: str, expected: float) -> None:
    assert word_error_rate(reference, hypothesis) == pytest.approx(expected)


def test_build_context_with_and_without_emotion() -> None:
    emotion = EmotionScores(distress=0.6, fear=0.2, sarcasm=0.05, calm=0.15)
    with_ser = PerceptionResult(
        transcript="Hi",
        asr_latency_ms=10,
        emotion=emotion,
        top_label="Distress",
        ser_confidence=0.6,
    )
    context = build_context(with_ser, "WelfareCheck", ["Agent: How are you?"])
    assert context.emotion_available and context.emotion == emotion
    degraded = build_context(
        PerceptionResult(transcript="Hi", asr_latency_ms=10),
        "WelfareCheck",
        ["Agent: How are you?"],
    )
    assert not degraded.emotion_available and degraded.ser_confidence is None


def test_mean_pool_head_shapes_and_strict_loading() -> None:
    import torch

    from services.perception.ser import MeanPoolHead

    head = MeanPoolHead(hidden_size=6, num_labels=8)
    frames = torch.randn(1, 50, 6)
    assert head(frames).shape == (1, 8)
    with pytest.raises(RuntimeError):
        head.load_state_dict({"dense.weight": torch.zeros(6, 6)}, strict=True)
