"""The context the response LLM works from: per call domain, several situations.

A live call is a short guided interview. The policy was trained on one agent question
followed by the caller's answer, so the call moves through a fixed list of goals (what the
agent needs to find out next). Each domain has one persona, purpose and meaning for each
action, and several situations: the facts of this particular call, its goals, and a caller
card that tells the person playing the caller who they are and what they might say. The LLM
words every turn itself; the goals only say what to ask about, not how. The example
questions and templates are used only when the LLM is unavailable or its output fails
validation, so a call never goes silent.
"""

import random
from dataclasses import dataclass

from shared.contracts import Action, Domain


@dataclass(frozen=True)
class Goal:
    aim: str  # what the agent needs to find out, given to the LLM
    example: str  # fallback wording of the question


@dataclass(frozen=True)
class Situation:
    id: str
    title: str
    summary: str  # one line for the situation picker
    facts: str  # the situation of this call, given to the LLM
    goals: tuple[Goal, ...]
    caller_role: str  # who the person playing the caller is
    try_lines: tuple[tuple[str, str], ...]  # (hint, line) suggestions for the caller


@dataclass(frozen=True)
class DomainContext:
    persona: str
    purpose: str
    actions: dict[Action, str]  # what each policy action means in this domain
    greeting: str  # fallback opening
    closing: str  # fallback closing
    situations: tuple[Situation, ...]  # the first is the default
    agent_name: str = ""  # shown on the Start Call screen
    agent_role: str = ""


SAFETY_RULES = (
    "Never ask for a PIN, OTP, password, card number or CVV, and never tell the caller to "
    "move money. Never promise an outcome, and give no medical, legal or financial advice. "
    "Never tell the caller they are safe, protected or in safe hands, that their account or "
    "money is secure, or that everything will be fine; reassure only by saying calmly what "
    "happens next. "
    "Do not invent facts, names, amounts or timelines beyond the situation you are given. "
    "Do not mention the safety policy, emotion scores, or that you are an AI system unless "
    "asked. Never contradict the decision you are given."
)

STYLE_RULES = (
    "Your words are spoken aloud by text-to-speech: plain conversational English, one or "
    "two short sentences, at most 40 words, no lists, no markdown, no emojis, no quotation "
    "marks, no stage directions."
)

SAME_WORDS = "Say it calmly, then in a new call say it worried"

CONTEXTS: dict[Domain, DomainContext] = {
    Domain.SUSPICIOUS_TRANSACTION: DomainContext(
        persona="Sara, a calm and professional fraud-prevention agent at the caller's bank",
        purpose=(
            "Verify a suspicious outgoing payment before it is released, and protect the "
            "customer from scams such as impersonation, urgent-transfer pressure and "
            "remote-access fraud."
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
        closing="Thank you, that's everything I needed for this payment. Goodbye.",
        agent_name="Sara",
        agent_role="Fraud prevention, your bank",
        situations=(
            Situation(
                id="held-transfer",
                title="Transfer to a new account",
                summary="A 150,000-rupee transfer to a new payee is on hold.",
                facts=(
                    "A transfer of 150,000 rupees from the customer's account to a new payee "
                    "account was requested today and is on hold pending this call."
                ),
                goals=(
                    Goal(
                        "whether the customer made or authorised the 150,000 rupee transfer",
                        "We noticed a transfer of 150,000 rupees to a new account. "
                        "Did you authorise it?",
                    ),
                    Goal(
                        "who the recipient is and how the customer knows them",
                        "Do you know the person you are sending this money to?",
                    ),
                    Goal(
                        "whether anyone asked them to move money urgently or keep the payment "
                        "secret",
                        "Has anyone asked you to move money quickly or keep this payment "
                        "secret?",
                    ),
                ),
                caller_role=(
                    "You asked your bank to send 150,000 rupees to a new account today. "
                    "The bank has put it on hold and is calling to check."
                ),
                try_lines=(
                    (SAME_WORDS, "Yes, I made it. It's for my brother's shop."),
                    ("Likely to escalate", "A man from the bank told me to move it quickly."),
                ),
            ),
            Situation(
                id="bank-impersonation",
                title="Savings moved during a phone call",
                summary="400,000 rupees of savings is being moved while the customer is on a call.",
                facts=(
                    "A request to move 400,000 rupees, nearly all of the customer's savings, to "
                    "another account was made today while the customer appeared to be on a "
                    "phone call, a pattern seen when fraudsters pretend to be the bank."
                ),
                goals=(
                    Goal(
                        "whether the customer is moving their savings themselves, and why",
                        "We see a request to move 400,000 rupees of your savings. "
                        "Are you making this transfer yourself?",
                    ),
                    Goal(
                        "whether anyone claiming to be from the bank, police or a government "
                        "office has contacted them about their account",
                        "Has anyone called you saying they are from the bank or the police?",
                    ),
                    Goal(
                        "whether they have shared any codes or installed any app because "
                        "someone asked them to",
                        "Has anyone asked you to share a code or install an app on your phone?",
                    ),
                ),
                caller_role=(
                    "You are moving most of your savings, 400,000 rupees, to another account. "
                    "Your bank noticed and is calling you."
                ),
                try_lines=(
                    (SAME_WORDS, "Yes, I'm moving it myself to my new account."),
                    (
                        "Likely to escalate",
                        "A man from the bank said my account was hacked and to move it.",
                    ),
                ),
            ),
            Situation(
                id="prize-fee",
                title="Fee to claim a prize",
                summary="25,000 rupees is going to a mobile wallet linked to prize scams.",
                facts=(
                    "The customer is sending 25,000 rupees to a mobile wallet that has received "
                    "many similar payments, a pattern seen in lottery and prize scams."
                ),
                goals=(
                    Goal(
                        "what the 25,000 rupee payment to the mobile wallet is for",
                        "You're sending 25,000 rupees to a mobile wallet. What is the payment "
                        "for?",
                    ),
                    Goal(
                        "who asked them to pay and how that person contacted them",
                        "Who asked you to make this payment, and how did they contact you?",
                    ),
                    Goal(
                        "whether they have been asked to pay more later or to keep it quiet",
                        "Have they asked you to pay anything more, or to keep this quiet?",
                    ),
                ),
                caller_role=(
                    "You are sending 25,000 rupees to a mobile wallet number. Your bank has "
                    "paused the payment and is calling you."
                ),
                try_lines=(
                    (SAME_WORDS, "It's for an online order I placed last week."),
                    ("Likely to escalate", "It's the tax on a motorbike I won in a lucky draw."),
                ),
            ),
        ),
    ),
    Domain.WELFARE_CHECK: DomainContext(
        persona="Amina, a warm and patient welfare-check caller from a community care service",
        purpose=(
            "Check in on an elderly or vulnerable person: their wellbeing, whether they are "
            "getting the help they need, and whether they are safe at home."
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
        greeting="Hello, this is Amina from the community care service.",
        closing="Thank you for talking with me. I'll call again next week. Take care.",
        agent_name="Amina",
        agent_role="Community care service",
        situations=(
            Situation(
                id="weekly-check-in",
                title="Weekly check-in",
                summary="The person's regular weekly wellbeing call.",
                facts="This is the person's regular weekly check-in call.",
                goals=(
                    Goal(
                        "how the person has been feeling this week",
                        "How have you been feeling this week?",
                    ),
                    Goal(
                        "whether someone is helping with shopping and medicines",
                        "Is anyone helping you with shopping and your medicines at the moment?",
                    ),
                    Goal("whether they feel safe at home", "Do you feel safe at home?"),
                ),
                caller_role=(
                    "You are an older person who lives alone. The community care service "
                    "calls you every week to see how you are."
                ),
                try_lines=(
                    (SAME_WORDS, "I'm fine, same as always."),
                    ("Likely to escalate", "My nephew shouts at me and takes my pension."),
                ),
            ),
            Situation(
                id="after-discharge",
                title="Home from hospital",
                summary="A follow-up three days after leaving hospital.",
                facts=(
                    "The person came home from hospital three days ago after a chest infection. "
                    "This call checks how their recovery is going."
                ),
                goals=(
                    Goal(
                        "how they have been feeling since coming home from hospital",
                        "How have you been feeling since you came home from hospital?",
                    ),
                    Goal(
                        "whether they are taking the medicines the hospital gave them",
                        "Are you managing to take the medicines the hospital gave you?",
                    ),
                    Goal(
                        "whether someone is around to help them during the day",
                        "Is someone around to help you during the day?",
                    ),
                ),
                caller_role=(
                    "You came home from hospital three days ago after a chest infection. The "
                    "care service is calling to see how you are recovering."
                ),
                try_lines=(
                    (SAME_WORDS, "I'm getting better, just a bit tired."),
                    ("Likely to escalate", "I can't catch my breath and I'm alone all day."),
                ),
            ),
            Situation(
                id="missed-medicine",
                title="Medicine not collected",
                summary="The monthly blood-pressure medicine was not picked up.",
                facts=(
                    "The pharmacy told the care service that the person did not collect their "
                    "monthly blood-pressure medicine this week."
                ),
                goals=(
                    Goal(
                        "whether they still have enough of their blood-pressure medicine at "
                        "home",
                        "The pharmacy says your blood-pressure medicine wasn't collected. "
                        "Do you have enough at home?",
                    ),
                    Goal(
                        "what stopped them collecting it, and whether they can get to the "
                        "pharmacy",
                        "Is anything making it hard to get to the pharmacy?",
                    ),
                    Goal(
                        "whether anyone helps them manage their medicines",
                        "Does anyone help you keep track of your medicines?",
                    ),
                ),
                caller_role=(
                    "You did not pick up your monthly blood-pressure medicine this week. The "
                    "care service heard from the pharmacy and is calling you."
                ),
                try_lines=(
                    (SAME_WORDS, "I still have a few tablets left, it's alright."),
                    ("Likely to escalate", "My son keeps my tablets and he's been away a week."),
                ),
            ),
        ),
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


def situation(domain: Domain, situation_id: str | None = None) -> Situation:
    """The named situation; the domain's default when None; a random one for "random"."""
    options = CONTEXTS[domain].situations
    if situation_id is None:
        return options[0]
    if situation_id == "random":
        return random.choice(options)
    for option in options:
        if option.id == situation_id:
            return option
    raise KeyError(f"unknown situation {situation_id!r} for {domain.value}")


def goal(domain: Domain, step: int, situation_id: str | None = None) -> Goal | None:
    """The goal at position step, or None when the interview is finished."""
    goals = situation(domain, situation_id).goals
    return goals[step] if step < len(goals) else None
