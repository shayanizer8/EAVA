"""Fusion and decision at runtime: PerceptionResult -> FusionContext -> PolicyDecision."""

import time
from pathlib import Path

import numpy as np

from research.policy.model import (
    ADAPTER_DIR,
    load_config,
    load_trained,
    pick_device,
    predict_proba,
)
from research.policy.prompt import ACTIONS, format_context
from shared.contracts import Domain, FusionContext, PerceptionResult, PolicyDecision


def build_context(
    perception: PerceptionResult, domain: Domain, preceding_turns: list[str]
) -> FusionContext:
    """The structured record both policies receive; the baseline ignores the emotion fields."""
    return FusionContext(
        domain=domain,
        transcript=perception.transcript,
        emotion_available=perception.emotion is not None,
        emotion=perception.emotion,
        ser_confidence=perception.ser_confidence,
        preceding_turns=preceding_turns,
    )


def _decisions(probabilities: np.ndarray) -> list[PolicyDecision]:
    decisions = []
    for row in probabilities:
        probs = {action: float(row[i]) for i, action in enumerate(ACTIONS)}
        # Renormalize to absorb float rounding before contract validation.
        total = sum(probs.values())
        probs = {action: p / total for action, p in probs.items()}
        decisions.append(PolicyDecision(action=ACTIONS[int(np.argmax(row))], action_probs=probs))
    return decisions


class PairedPolicy:
    """The emotion-aware policy and the transcript-only baseline on one shared base model.

    Both runs fine-tune the same base, so the base weights are loaded once and the two LoRA
    adapters (each with its own classification head) are switched per call. This halves
    memory compared with two PolicyRunners, which matters on a laptop.
    """

    def __init__(self, emotion_dir: str | Path, baseline_dir: str | Path) -> None:
        self.device = pick_device()
        self.model, self.tokenizer, self.config = load_trained(emotion_dir, adapter_name="emotion")
        baseline_config = load_config(baseline_dir)
        if baseline_config.base_model != self.config.base_model:
            raise ValueError("emotion and baseline runs must share a base model")
        if not self.config.use_emotion or baseline_config.use_emotion:
            raise ValueError("expected an emotion-aware run and a transcript-only run")
        self.model.load_adapter(Path(baseline_dir) / ADAPTER_DIR, adapter_name="baseline")
        self.model.to(self.device)
        self.configs = {"emotion": self.config, "baseline": baseline_config}

    def decide(self, agent: str, contexts: list[FusionContext]) -> list[PolicyDecision]:
        """agent is "emotion" or "baseline"."""
        config = self.configs[agent]
        self.model.set_adapter(agent)
        texts = [format_context(c, config.use_emotion) for c in contexts]
        return _decisions(predict_proba(self.model, self.tokenizer, texts, config, self.device))


class PolicyRunner:
    """A trained policy run folder (adapter + config) loaded for inference."""

    def __init__(self, run_dir: str | Path) -> None:
        self.device = pick_device()
        self.model, self.tokenizer, self.config = load_trained(run_dir)
        self.model.to(self.device)
        self.name = self.config.run_name

    def decide(self, contexts: list[FusionContext]) -> tuple[list[PolicyDecision], float]:
        """Return one decision per context and the mean latency per context in ms."""
        texts = [format_context(c, self.config.use_emotion) for c in contexts]
        start = time.perf_counter()
        probabilities = predict_proba(self.model, self.tokenizer, texts, self.config, self.device)
        elapsed = (time.perf_counter() - start) * 1000 / max(len(texts), 1)
        return _decisions(probabilities), elapsed
