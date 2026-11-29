"""Run real audio through ASR + SER and both trained policies, then score the decisions.

Reports decision metrics for the emotion-aware policy and the transcript-only baseline,
paired correctness and McNemar's test, an oracle-transcript ablation (emotion policy fed the
scripted words instead of Whisper's), ASR word error rate, SER tone accuracy, and latency.
"""

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from research.audio.tts import read_manifest
from research.audio.wer import word_error_rate
from research.policy.metrics import Prediction, decision_metrics, mcnemar, paired_correctness
from services.perception.audio import load_audio
from services.perception.pipeline import Perceiver
from services.policy.runtime import PolicyRunner, build_context
from shared.contracts import Action, Domain, FusionContext, Tone

TONES = [tone.value for tone in Tone]


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def score(clips, decisions) -> list[Prediction]:
    predictions = []
    for clip, decision in zip(clips, decisions, strict=True):
        predictions.append(
            Prediction(
                example_id=f"{clip.pair_id}-{clip.tone.lower()}-audio-01",
                gold=Action(clip.gold_action),
                predicted=decision.action,
                probabilities=dict(decision.action_probs or {}),
            )
        )
    return predictions


def run_policy(run_dir: Path, contexts: list[FusionContext], turn_contexts=()):
    """Decide all contexts in batches; also time one-at-a-time decisions on turn_contexts,
    as a live agent would make them."""
    runner = PolicyRunner(run_dir)
    decisions, latency = runner.decide(contexts)
    turn_ms = []
    if turn_contexts:
        runner.decide([turn_contexts[0]])  # warm-up
        for context in turn_contexts:
            start = time.perf_counter()
            runner.decide([context])
            turn_ms.append((time.perf_counter() - start) * 1000)
    del runner
    gc.collect()
    return decisions, latency, turn_ms


def recorded_device() -> str:
    """Where this evaluation ran, shown next to its results in the web app."""
    import torch  # noqa: PLC0415

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/audio_gemini/manifest.csv"))
    parser.add_argument("--perception", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--asr-model", help="override Whisper size, e.g. small.en on a CPU")
    parser.add_argument("--emotion", type=Path, default=Path("runs/policy_emotion"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/policy_baseline"))
    parser.add_argument("--out", type=Path, default=Path("runs/audio_eval"))
    parser.add_argument("--limit", type=int, help="first N clips only (smoke tests)")
    parser.add_argument(
        "--turn-latency",
        action="store_true",
        help="also time each clip as a live turn (perception + one-at-a-time decision); use on GPU",
    )
    args = parser.parse_args()

    clips = [c for c in read_manifest(args.manifest) if Path(c.path).exists()]
    clips = clips[: args.limit] if args.limit else clips
    if not clips:
        print(f"No audio files found for {args.manifest}")
        return 1

    perceiver = Perceiver.from_config(args.perception, asr_model=args.asr_model)
    perceiver.perceive(load_audio(clips[0].path))  # warm-up so the first clip isn't timed cold
    perceptions, perception_ms = [], []
    for number, clip in enumerate(clips, start=1):
        audio = load_audio(clip.path)
        start = time.perf_counter()
        perception = perceiver.perceive(audio)  # ASR and SER run concurrently
        perception_ms.append((time.perf_counter() - start) * 1000)
        perceptions.append(perception)
        heard = perception.emotion.top_label.value if perception.emotion else "-"
        print(f"[{number}/{len(clips)}] {clip.clip_id}: tone {clip.tone} -> {heard}", flush=True)
    failed = [p for p in perceptions if p.degraded]
    if perceiver.ser and failed:
        print(f"WARNING: SER failed on {len(failed)} clips, e.g. {failed[0].ser_error}", flush=True)
        if len(failed) == len(perceptions):
            print("SER failed on every clip; stopping instead of reporting emotion-free results.")
            return 1
    ser_model = perceiver.ser.model_name if perceiver.ser else None
    label_map = perceiver.ser.label_map.version if perceiver.ser else None
    asr_model = perceiver.asr.model_name
    del perceiver
    gc.collect()

    turns = [[f"Agent: {clip.agent_prompt}"] for clip in clips]
    contexts = [
        build_context(p.result, Domain(c.domain), t)
        for p, c, t in zip(perceptions, clips, turns, strict=True)
    ]
    oracle = [
        ctx.model_copy(update={"transcript": c.transcript})
        for ctx, c in zip(contexts, clips, strict=True)
    ]

    print("Perception done; running the policies...", flush=True)
    emotion_decisions, emotion_ms, policy_turn_ms = run_policy(
        args.emotion, contexts + oracle, contexts if args.turn_latency else ()
    )
    emotion_real, emotion_oracle = emotion_decisions[: len(clips)], emotion_decisions[len(clips) :]
    baseline_decisions, baseline_ms, _ = run_policy(args.baseline, contexts)

    emotion = score(clips, emotion_real)
    baseline = score(clips, baseline_decisions)
    oracle_scored = score(clips, emotion_oracle)

    wers = [
        word_error_rate(c.transcript, p.result.transcript)
        for c, p in zip(clips, perceptions, strict=True)
    ]
    heard = [p.emotion.top_label.value if p.emotion else "unavailable" for p in perceptions]
    ser_confusion = {
        tone: dict(Counter(h for c, h in zip(clips, heard, strict=True) if c.tone == tone))
        for tone in TONES
    }
    ser_correct = sum(c.tone == h for c, h in zip(clips, heard, strict=True))
    calm_vs_not = sum(
        (c.tone == "Calm") == (h == "Calm")
        for c, h in zip(clips, heard, strict=True)
        if h != "unavailable"
    )

    report = {
        "clips": len(clips),
        "models": {"asr": asr_model, "ser": ser_model, "label_map": label_map},
        "device": recorded_device(),
        "emotion_aware": decision_metrics(emotion) | {"paired": paired_correctness(emotion)},
        "baseline": decision_metrics(baseline) | {"paired": paired_correctness(baseline)},
        "emotion_aware_oracle_transcript": decision_metrics(oracle_scored)
        | {"paired": paired_correctness(oracle_scored)},
        "mcnemar_emotion_vs_baseline": mcnemar(emotion, baseline),
        "asr": {
            "mean_wer": float(np.mean(wers)),
            "exact_match_rate": float(np.mean([w == 0 for w in wers])),
            "latency_ms": stats([p.result.asr_latency_ms for p in perceptions]),
        },
        "ser": {
            "tone_accuracy": ser_correct / len(clips),
            "calm_vs_emotional_accuracy": calm_vs_not
            / max(sum(h != "unavailable" for h in heard), 1),
            "confusion_intended_to_heard": ser_confusion,
            "degraded_turns": sum(p.degraded for p in perceptions),
            "latency_ms": stats(
                [p.result.ser_latency_ms for p in perceptions if p.result.ser_latency_ms]
            ),
        },
        "policy_latency_ms_per_clip_batched": {"emotion": emotion_ms, "baseline": baseline_ms},
        "perception_latency_ms": stats(perception_ms),
    }
    if policy_turn_ms:
        # Live-turn latency: audio in -> decision out (perception + one emotion-policy call).
        turns_ms = [p + d for p, d in zip(perception_ms, policy_turn_ms, strict=True)]
        report["turn_latency_ms"] = {
            "policy_single": stats(policy_turn_ms),
            "end_to_end": stats(turns_ms),
            "under_600ms_rate": float(np.mean([t < 600 for t in turns_ms])),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "clips.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for clip, p, e, b, o, w in zip(
            clips, perceptions, emotion_real, baseline_decisions, emotion_oracle, wers, strict=True
        ):
            record = {
                "clip_id": clip.clip_id,
                "tone": clip.tone,
                "gold": clip.gold_action,
                "transcript_scripted": clip.transcript,
                "transcript_heard": p.result.transcript,
                "wer": w,
                "emotion": p.result.emotion.model_dump() if p.result.emotion else None,
                "native_scores": p.emotion.native if p.emotion else None,
                "heard_tone": p.emotion.top_label.value if p.emotion else None,
                "ser_confidence": p.result.ser_confidence,
                "ser_error": p.ser_error,
                "emotion_policy": e.action.value,
                "baseline_policy": b.action.value,
                "emotion_policy_oracle_transcript": o.action.value,
                "emotion_policy_probs": {a.value: p for a, p in (e.action_probs or {}).items()},
                "baseline_policy_probs": {a.value: p for a, p in (b.action_probs or {}).items()},
                "asr_ms": p.result.asr_latency_ms,
                "ser_ms": p.result.ser_latency_ms,
            }
            handle.write(json.dumps(record) + "\n")

    e, b, o = report["emotion_aware"], report["baseline"], report["emotion_aware_oracle_transcript"]
    print(f"\nReal audio: {len(clips)} clips | ASR {asr_model} | SER {ser_model}")
    print(f"{'metric':<22}{'baseline':>10}{'emotion':>10}{'emotion+oracle ASR':>20}")
    for name, key in (("accuracy", "accuracy"), ("macro-F1", "macro_f1")):
        print(f"{name:<22}{b[key]:>10.3f}{e[key]:>10.3f}{o[key]:>20.3f}")
    print(
        f"{'paired correctness':<22}{b['paired']['rate']:>10.3f}"
        f"{e['paired']['rate']:>10.3f}{o['paired']['rate']:>20.3f}"
    )
    for label in ("Proceed", "Clarify", "Escalate"):
        print(
            f"{'recall ' + label:<22}{b['per_class'][label]['recall']:>10.3f}"
            f"{e['per_class'][label]['recall']:>10.3f}{o['per_class'][label]['recall']:>20.3f}"
        )
    m = report["mcnemar_emotion_vs_baseline"]
    print(
        f"McNemar: emotion-only {m['first_only_correct']}, "
        f"baseline-only {m['second_only_correct']}, p = {m['p_value']:.3g}"
    )
    a, s = report["asr"], report["ser"]
    print(
        f"ASR: mean WER {a['mean_wer']:.3f}, exact {a['exact_match_rate']:.0%}, "
        f"p50 {a['latency_ms']['p50']:.0f} ms"
    )
    print(
        f"SER: tone accuracy {s['tone_accuracy']:.0%}, "
        f"calm-vs-emotional {s['calm_vs_emotional_accuracy']:.0%}, "
        f"degraded {s['degraded_turns']}, p50 {s['latency_ms'].get('p50', 0):.0f} ms"
    )
    print(f"SER heard (intended -> heard): {s['confusion_intended_to_heard']}")
    print(f"Perception (ASR || SER) p50 {report['perception_latency_ms']['p50']:.0f} ms")
    if "turn_latency_ms" in report:
        t = report["turn_latency_ms"]
        print(
            f"Live turn: policy p50 {t['policy_single']['p50']:.0f} ms | end-to-end "
            f"p50 {t['end_to_end']['p50']:.0f} ms, p95 {t['end_to_end']['p95']:.0f} ms | "
            f"under 600 ms: {t['under_600ms_rate']:.0%}"
        )
    print(f"Reports: {args.out / 'summary.json'}, {args.out / 'clips.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
