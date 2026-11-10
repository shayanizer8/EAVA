"""What the agent says: the scripted questions of each call domain and template replies.

The decision policy was trained on one agent question followed by the caller's answer, so a
live call is a short scripted interview: the agent asks a question, the caller answers, the
policy decides, and the agent replies for that action. Proceed moves to the next question;
Clarify asks a follow-up on the same topic; Escalate hands the call to a human reviewer.
"""

from dataclasses import dataclass

from shared.contracts import Action, Domain


@dataclass(frozen=True)
class CallScript:
    greeting: str
    questions: tuple[str, ...]
    closing: str


SCRIPTS: dict[Domain, CallScript] = {
    Domain.SUSPICIOUS_TRANSACTION: CallScript(
        greeting="Hello, this is the fraud prevention line from your bank.",
        questions=(
            "We noticed a transfer of 150,000 rupees to a new account. Did you authorise it?",
            "Do you know the person you are sending this money to?",
            "Has anyone asked you to move money quickly or keep this payment secret?",
        ),
        closing="Thank you, that's everything I needed. Your account is secure. Goodbye.",
    ),
    Domain.WELFARE_CHECK: CallScript(
        greeting="Hello, this is your weekly welfare check call.",
        questions=(
            "How have you been feeling this week?",
            "Is anyone helping you with shopping and your medicines at the moment?",
            "Do you feel safe at home?",
        ),
        closing="Thank you for talking with me. I'll call again next week. Take care.",
    ),
}

# Fallback replies when the response LLM is unavailable. Proceed replies are followed by the
# next scripted question, so they are only a short acknowledgement.
TEMPLATES: dict[Domain, dict[Action, str]] = {
    Domain.SUSPICIOUS_TRANSACTION: {
        Action.PROCEED: "Thank you, that's confirmed.",
        Action.CLARIFY: (
            "Before we continue, can you tell me who asked you to make this payment and how "
            "they contacted you?"
        ),
        Action.ESCALATE: (
            "I'm putting this payment on hold and passing your case to a human fraud reviewer "
            "for your security. Someone will contact you shortly."
        ),
    },
    Domain.WELFARE_CHECK: {
        Action.PROCEED: "Thank you, I'm glad to hear that.",
        Action.CLARIFY: (
            "I'd like to make sure I understand. Could you tell me a bit more about that?"
        ),
        Action.ESCALATE: (
            "Thank you for telling me. I'm passing this to a member of our care team so a "
            "person can follow up with you today."
        ),
    },
}


def next_question(domain: Domain, step: int) -> str | None:
    """The scripted question at position step, or None when the script is finished."""
    questions = SCRIPTS[domain].questions
    return questions[step] if step < len(questions) else None
