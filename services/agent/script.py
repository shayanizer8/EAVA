"""The context the response LLM works from, per call domain, plus emergency fallbacks.

A live call is a short guided interview. The policy was trained on one agent question
followed by the caller's answer, so the call moves through a fixed list of goals (what the
agent needs to find out next). The LLM words every turn itself; the goals only say what to
ask about, not how. The example questions and templates are used only when the LLM is
unavailable or its output fails validation, so a call never goes silent.
"""

from dataclasses import dataclass

from shared.contracts import Action, Domain


@dataclass(frozen=True)
class Goal:
    aim: str  # what the agent needs to find out, given to the LLM
    example: str  # fallback wording of the question


@dataclass(frozen=True)
class DomainContext:
    persona: str
    purpose: str
    facts: str  # the situation of the live demo call
    goals: tuple[Goal, ...]
    actions: dict[Action, str]  # what each policy action means in this domain
    greeting: str  # fallback opening
    closing: str  # fallback closing


SAFETY_RULES = (
    "Never ask for a PIN, OTP, password, card number or CVV, and never tell the caller to "
    "move money. Never promise an outcome, and give no medical, legal or financial advice. "
    "Do not invent facts, names, amounts or timelines beyond the situation you are given. "
    "Do not mention the safety policy, emotion scores, or that you are an AI system unless "
    "asked. Never contradict the decision you are given."
)

STYLE_RULES = (
    "Your words are spoken aloud by text-to-speech: plain conversational English, one or "
    "two short sentences, at most 40 words, no lists, no markdown, no emojis, no quotation "
    "marks, no stage directions."
)

CONTEXTS: dict[Domain, DomainContext] = {
    Domain.SUSPICIOUS_TRANSACTION: DomainContext(
        persona="Sara, a calm and professional fraud-prevention agent at the caller's bank",
        purpose=(
            "Verify a suspicious outgoing payment before it is released, and protect the "
            "customer from scams such as impersonation, urgent-transfer pressure and "
            "remote-access fraud."
        ),
        facts=(
            "A transfer of 150,000 rupees from the customer's account to a new payee account "
            "was requested today and is on hold pending this call."
        ),
        goals=(
            Goal(
                "whether the customer made or authorised the 150,000 rupee transfer",
                "We noticed a transfer of 150,000 rupees to a new account. Did you authorise it?",
            ),
            Goal(
                "who the recipient is and how the customer knows them",
                "Do you know the person you are sending this money to?",
            ),
            Goal(
                "whether anyone asked them to move money urgently or keep the payment secret",
                "Has anyone asked you to move money quickly or keep this payment secret?",
            ),
        ),
        actions={
            Action.PROCEED: "the answer is satisfactory; continue the verification",
            Action.CLARIFY: (
                "the answer is uncertain or does not fit how the caller sounds; the payment "
                "stays on hold and you verify before moving on"
            ),
            Action.ESCALATE: (
                "likely fraud or a customer at risk; the payment is held and the case goes to "
                "a human fraud specialist who will contact the customer shortly"
            ),
        },
        greeting="Hello, this is Sara from your bank's fraud prevention team.",
        closing="Thank you, that's everything I needed. Your account is secure. Goodbye.",
    ),
    Domain.WELFARE_CHECK: DomainContext(
        persona="Amina, a warm and patient welfare-check caller from a community care service",
        purpose=(
            "Check in on an elderly or vulnerable person: their wellbeing, whether they are "
            "getting the help they need, and whether they are safe at home."
        ),
        facts="This is the person's regular weekly check-in call.",
        goals=(
            Goal(
                "how the person has been feeling this week", "How have you been feeling this week?"
            ),
            Goal(
                "whether someone is helping with shopping and medicines",
                "Is anyone helping you with shopping and your medicines at the moment?",
            ),
            Goal("whether they feel safe at home", "Do you feel safe at home?"),
        ),
        actions={
            Action.PROCEED: "the answer is reassuring; continue the check-in",
            Action.CLARIFY: (
                "something may be wrong or the answer does not fit how they sound; gently "
                "find out more before moving on"
            ),
            Action.ESCALATE: (
                "the person may be unsafe, unwell or in distress; a member of the care team "
                "will follow up with them in person today"
            ),
        },
        greeting=(
            "Hello, this is Amina from the community care service, calling for your weekly "
            "check-in."
        ),
        closing="Thank you for talking with me. I'll call again next week. Take care.",
    ),
}

# Fallback replies, used only when the LLM is unavailable or fails validation.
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


def goal(domain: Domain, step: int) -> Goal | None:
    """The goal at position step, or None when the interview is finished."""
    goals = CONTEXTS[domain].goals
    return goals[step] if step < len(goals) else None
