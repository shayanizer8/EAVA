"""Fusion and decision at runtime: PerceptionResult -> FusionContext -> PolicyDecision."""

import time
from pathlib import Path

import numpy as np

from research.policy.model import load_trained, pick_device, predict_proba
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
        decisions = []
        for row in probabilities:
            probs = {action: float(row[i]) for i, action in enumerate(ACTIONS)}
            # Renormalize to absorb float rounding before contract validation.
            total = sum(probs.values())
            probs = {action: p / total for action, p in probs.items()}
            decisions.append(
                PolicyDecision(action=ACTIONS[int(np.argmax(row))], action_probs=probs)
            )
        return decisions, elapsed
