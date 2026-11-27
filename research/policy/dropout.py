"""Emotion dropout: during training, hide the emotion reading on some examples.

With the reading hidden, the policy must decide from the words alone, which stops it
learning the shortcut "calm voice, so it's fine" and teaches it to read alarming words the
way the transcript-only policy does. A hidden example takes the pair's fallback action,
the label the dataset already uses when emotion is unavailable (the agreed action when
both tones share it, otherwise Clarify).
"""

from shared.contracts import Action, EmotionProfile, FusionContext, PolicyExample


def hide_emotion(context: FusionContext) -> FusionContext:
    """The same context as if the emotion recognizer had failed."""
    return context.model_copy(
        update={"emotion_available": False, "emotion": None, "ser_confidence": None}
    )


def fallback_actions(rows: list[PolicyExample]) -> dict[str, Action]:
    """Map each pair to its no-emotion action, taken from its unavailable examples or,
    if a pair has none, derived from its tone versions."""
    unavailable: dict[str, Action] = {}
    versions: dict[str, set[Action]] = {}
    for row in rows:
        if row.emotion_profile == EmotionProfile.UNAVAILABLE:
            unavailable[row.pair_id] = row.action
        else:
            versions.setdefault(row.pair_id, set()).add(row.action)
    result = {pair: (next(iter(a)) if len(a) == 1 else Action.CLARIFY) for pair, a in versions.items()}
    return result | unavailable
