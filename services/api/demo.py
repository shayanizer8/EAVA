"""Data for the side-by-side demo: the stored test scenarios, their recorded pipeline results
(the official GPU evaluation run), and the results tables with CSV/JSON export."""

import csv
import io
import json
from pathlib import Path

from research.audio.tts import read_manifest

METRICS = (
    ("accuracy", "Accuracy", "Share of clips given the expected action"),
    ("macro_f1", "Macro-F1", "Equal-weight F1 across Proceed, Clarify and Escalate"),
    ("paired", "Paired correctness", "Both clips of a pair receive their correct actions"),
    ("recall_Proceed", "Recall: Proceed", "Proceed clips answered Proceed"),
    ("recall_Clarify", "Recall: Clarify", "Clarify clips answered Clarify"),
    ("recall_Escalate", "Recall: Escalate", "Escalate clips answered Escalate"),
)


class DemoData:
    def __init__(self, manifest: Path, audio_results: Path, text_results: Path) -> None:
        self.manifest, self.audio_results, self.text_results = manifest, audio_results, text_results

    def clips(self) -> dict:
        if not self.manifest.exists():
            return {}
        return {c.clip_id: c for c in read_manifest(self.manifest) if Path(c.path).exists()}

    def stored(self) -> dict[str, dict]:
        path = self.audio_results / "clips.jsonl"
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as handle:
            return {row["clip_id"]: row for row in map(json.loads, handle)}

    def scenarios(self) -> list[dict]:
        stored = self.stored()
        pairs: dict[str, dict] = {}
        for clip in self.clips().values():
            pair = pairs.setdefault(
                clip.pair_id,
                {
                    "pair_id": clip.pair_id,
                    "domain": clip.domain,
                    "risk_tier": clip.risk_tier,
                    "agent_prompt": clip.agent_prompt,
                    "transcript": clip.transcript,
                    "voice": clip.voice_name,
                    "other_tone": None,
                    "clips": [],
                },
            )
            if clip.tone != "Calm":
                pair["other_tone"] = clip.tone
            pair["clips"].append(
                {
                    "clip_id": clip.clip_id,
                    "tone": clip.tone,
                    "gold": clip.gold_action,
                    "stored": _stored_view(stored.get(clip.clip_id)),
                }
            )
        for pair in pairs.values():
            pair["clips"].sort(key=lambda c: c["tone"] != "Calm")  # calm first
        return sorted(pairs.values(), key=lambda p: (p["domain"], p["pair_id"]))

    def results(self) -> dict:
        tables = {}
        summary_path = self.audio_results / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            device = summary.get("device") or "unrecorded hardware"
            tables["real_audio"] = {
                "title": f"Real audio ({summary['clips']} clips)",
                "note": (
                    f"Gemini TTS test clips through Whisper {summary['models']['asr']} + SER."
                ),
                "examples": summary["clips"],
                # Where the recorded decisions shown on the Demo screen were produced.
                "recorded": {"device": device, "asr": summary["models"]["asr"]},
                "rows": _rows(summary["baseline"], summary["emotion_aware"]),
                "mcnemar": summary["mcnemar_emotion_vs_baseline"],
                "latency": summary.get("turn_latency_ms"),
            }
        if self.text_results.exists():
            text = json.loads(self.text_results.read_text(encoding="utf-8"))
            tables["text_test"] = {
                "title": f"Text test set ({text['emotion_aware']['examples']} contexts)",
                "note": "Held-out structured contexts with synthetic emotion scores.",
                "examples": text["emotion_aware"]["examples"],
                "rows": _rows(text["baseline"], text["emotion_aware"]),
                "mcnemar": text["mcnemar_emotion_vs_baseline"],
                "latency": None,
            }
        return tables

    def export_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["test_set", "metric", "baseline", "emotion_aware"])
        for key, table in self.results().items():
            for row in table["rows"]:
                writer.writerow(
                    [key, row["key"], f"{row['baseline']:.4f}", f"{row['emotion']:.4f}"]
                )
            writer.writerow([key, "mcnemar_p_value", "", f"{table['mcnemar']['p_value']:.6f}"])
        return buffer.getvalue()


def _value(metrics: dict, key: str) -> float:
    if key == "paired":
        return metrics["paired"]["rate"]
    if key.startswith("recall_"):
        return metrics["per_class"][key.removeprefix("recall_")]["recall"]
    return metrics[key]


def _rows(baseline: dict, emotion: dict) -> list[dict]:
    return [
        {
            "key": key,
            "label": label,
            "description": description,
            "baseline": _value(baseline, key),
            "emotion": _value(emotion, key),
        }
        for key, label, description in METRICS
    ]


def _stored_view(row: dict | None) -> dict | None:
    if row is None:
        return None
    # Replies are written by the LLM on a live run; the recorded run has none.
    agents = {
        agent: {"action": row[key], "probs": row.get(f"{key}_probs") or None, "reply": None}
        for agent, key in (("emotion", "emotion_policy"), ("baseline", "baseline_policy"))
    }
    return {
        "transcript": row["transcript_heard"],
        "emotion": row["emotion"],
        "top_tone": row["heard_tone"],
        "ser_confidence": row["ser_confidence"],
        "degraded": row["emotion"] is None,
        "decisions": agents,
        "latency_ms": {"asr": row.get("asr_ms"), "ser": row.get("ser_ms")},
    }
