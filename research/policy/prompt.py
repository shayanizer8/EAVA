"""Turn a FusionContext into the text the policy model reads, and map actions to labels."""

from shared.contracts import Action, FusionContext

# Classifier label order. Index i is the model's output position for ACTIONS[i].
ACTIONS: tuple[Action, ...] = (Action.PROCEED, Action.CLARIFY, Action.ESCALATE)
LABEL_IDS: dict[Action, int] = {action: index for index, action in enumerate(ACTIONS)}

INSTRUCTION = (
    "You are the decision policy of a voice agent. Read the call context and choose "
    "Proceed, Clarify, or Escalate."
)


def format_context(context: FusionContext, use_emotion: bool) -> str:
    """Serialize one context. The baseline (use_emotion=False) never sees emotion fields."""
    lines = [INSTRUCTION, f"Domain: {context.domain}"]
    lines.extend(context.preceding_turns)
    lines.append(f"Caller: {context.transcript}")
    if use_emotion:
        if context.emotion is None:
            lines.append("Voice emotion: unavailable")
        else:
            emotion = context.emotion
            scores = (
                f"distress {emotion.distress:.2f}, fear {emotion.fear:.2f}, "
                f"sarcasm {emotion.sarcasm:.2f}, calm {emotion.calm:.2f}"
            )
            confidence = (
                f" (confidence {context.ser_confidence:.2f})"
                if context.ser_confidence is not None
                else ""
            )
            lines.append(f"Voice emotion: {scores}{confidence}")
    lines.append("Action:")
    return "\n".join(lines)
