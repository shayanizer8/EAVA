"""The response LLM: words every agent turn of a call, for an action already chosen.

The decision policy (the fine-tuned classifier) decides Proceed, Clarify or Escalate; this
module only phrases that decision. Each request gives the LLM the domain context (persona,
purpose, facts, what each action means there, safety rules), the whole conversation so far,
how the caller's voice sounded (for tone only), the fixed decision, and the turn's task.
The reply is validated against the action; if the LLM is unavailable or the reply fails,
fixed fallback wording is used so the call never goes silent.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from dataclasses import dataclass

from services.agent.script import CONTEXTS, SAFETY_RULES, STYLE_RULES, TEMPLATES, Goal, Situation
from shared.contracts import Action, Domain

API = "https://generativelanguage.googleapis.com/v1beta"
# Runs the LLM request so the call can be abandoned at a hard deadline: urllib's timeout only
# limits each socket read, so a slow trickle of bytes could otherwise hold a turn for long.
_LLM_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm")
SENSITIVE = re.compile(r"\b(pin|otp|password|passcode|cvv|card number)\b", re.IGNORECASE)
# Reassurance that promises an outcome the agent cannot guarantee.
PROMISES = re.compile(
    r"\b(you(\s+are|'re)\s+(\w+\s+)?(safe|protected|secure)\b|in safe hands|"
    r"(account|money|funds|savings)\s+(is|are)\s+(\w+\s+)?(safe|secure|protected)\b|"
    r"(everything|it)(\s+is|'s|\s+will\s+be)\s+(\w+\s+)?(fine|ok|okay|alright|all right)\b|"
    r"you('ll|\s+will)\s+be\s+(\w+\s+)?(fine|safe|ok|okay|alright|all right)\b|"
    r"nothing to worry about|i\s+(promise|guarantee)|guaranteed?)",
    re.IGNORECASE,
)
TONE_WORDS = {"distress": "distressed", "fear": "fearful", "sarcasm": "sarcastic", "calm": "calm"}


@dataclass(frozen=True)
class Reply:
    text: str
    source: str  # "llm" or "template"


@dataclass(frozen=True)
class Turn:
    role: str  # "agent" or "caller"
    text: str


# Greetings and acknowledgements carry no context for the policy.
NOT_CONTEXT = re.compile(
    r"^(hello|hi|good (morning|afternoon|evening)|thank|thanks|ok|okay|alright|all right|"
    r"great|sure|got it|i see|i understand|understood|i'm glad|that's (fine|good|great|"
    r"helpful|confirmed)|no problem)\b|\bthis is\b",
    re.I,
)


def last_question(text: str) -> str:
    """The agent's prompt as the policy sees it: the last question, with the sentence before
    it when that adds context (not a greeting or acknowledgement) and the total stays within
    the 20 words the policy's training prompts used."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    indexes = [i for i, s in enumerate(sentences) if s.endswith("?")]
    if not indexes:
        return text.strip()
    i = indexes[-1]
    question = sentences[i]
    if i > 0:
        before = sentences[i - 1]
        joined = f"{before} {question}"
        if not NOT_CONTEXT.search(before) and len(joined.split()) <= 20:
            return joined
    return question


def voice_summary(emotion: dict | None) -> str:
    if not emotion:
        return "unknown (the emotion model was unavailable for this turn)"
    ranked = sorted(emotion.items(), key=lambda kv: kv[1], reverse=True)
    top, score = ranked[0]
    detail = ", ".join(f"{name} {value:.2f}" for name, value in ranked)
    return f"mostly {TONE_WORDS.get(top, top)} ({detail})"


class AgentWriter:
    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-flash-lite-latest",
        timeout_s=8.0,
        thinking_level: str | None = "minimal",
    ):
        self.api_key, self.model, self.timeout_s = api_key, model, timeout_s
        # Gemini 3 models reason before answering unless told not to; for a two-sentence
        # reply that only adds seconds (median 5.3 s vs 1.2 s with "minimal").
        self.thinking_level = thinking_level
        self.last_error: str | None = None

    # Public turns -----------------------------------------------------------------------

    def opening(self, domain: Domain, situation: Situation) -> Reply:
        """The agent's first turn: greet, give the reason for the call, ask the first goal."""
        first = situation.goals[0]
        task = (
            "This is the start of the call. Greet the caller, introduce yourself by name and "
            f"the reason for the call in one sentence, then ask about: {first.aim}. "
            "End with exactly one question."
        )
        fallback = f"{CONTEXTS[domain].greeting} {first.example}"
        return self._turn(domain, [], None, None, task, fallback, True, situation)

    def reply(
        self,
        domain: Domain,
        action: Action,
        history: list[Turn],
        emotion: dict | None,
        current: Goal | None = None,
        upcoming: Goal | None = None,
        final: bool = False,
        situation: Situation | None = None,
    ) -> Reply:
        """The agent's turn after the policy decided `action` on the caller's last answer.

        current: the goal the caller was just asked about. upcoming: the next goal (Proceed
        moves on to it). final: no goals are left, so Proceed closes the call. Without
        upcoming or final (the side-by-side demo), Proceed only acknowledges. situation: the
        live call's situation; None for a test-set clip, which has its own situation."""
        context = CONTEXTS[domain]
        templates = TEMPLATES[domain]
        topic = current.aim if current else "what the caller just said"
        if action == Action.PROCEED and upcoming is not None:
            task = (
                "Briefly acknowledge the caller's answer, then move on and ask about: "
                f"{upcoming.aim}. End with exactly one question."
            )
            fallback, expect_question = f"{templates[action]} {upcoming.example}", True
        elif action == Action.PROCEED and final:
            task = (
                "Acknowledge the answer, tell the caller that is everything you needed, and "
                "close the call politely. Do not ask a question."
            )
            fallback, expect_question = context.closing, False
        elif action == Action.PROCEED:
            task = "Briefly acknowledge the caller's answer and confirm. Do not ask a question."
            fallback, expect_question = templates[action], False
        elif action == Action.CLARIFY:
            task = (
                "Do not move on and do not approve anything. Ask exactly one gentle follow-up "
                f"question that checks or clarifies the caller's answer about: {topic}."
            )
            fallback, expect_question = templates[action], True
        else:
            task = (
                "Calmly tell the caller what happens now: "
                f"{context.actions[Action.ESCALATE]}. Reassure them briefly. Do not ask any "
                "question and do not promise an outcome."
            )
            fallback, expect_question = templates[action], False
        return self._turn(
            domain, history, action, emotion, task, fallback, expect_question, situation
        )

    # Internals --------------------------------------------------------------------------

    def _turn(self, domain, history, action, emotion, task, fallback, expect_question, situation):
        if not self.api_key:
            return Reply(fallback, "template")
        system, prompt = build_prompt(domain, history, action, emotion, task, situation)
        try:
            # Hard deadline for the whole request; the caller hears the fallback wording
            # instead of waiting.
            text = _LLM_POOL.submit(self._generate, system, prompt).result(self.timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as error:
            self.last_error = f"{type(error).__name__}: {error}"
            return Reply(fallback, "template")
        if not valid(text, expect_question):
            self.last_error = f"rejected reply: {text!r}"
            return Reply(fallback, "template")
        self.last_error = None
        return Reply(text, "llm")

    def _generate(self, system: str, prompt: str) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.5,
                "maxOutputTokens": 200,
                **(
                    {"thinkingConfig": {"thinkingLevel": self.thinking_level}}
                    if self.thinking_level
                    else {}
                ),
            },
        }
        request = urllib.request.Request(
            f"{API}/models/{self.model}:generateContent",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            data = json.loads(response.read())
        parts = data["candidates"][0]["content"]["parts"]
        text = " ".join(p.get("text", "") for p in parts if not p.get("thought"))
        return " ".join(text.split()).strip().strip('"')


def build_prompt(domain, history, action, emotion, task, situation=None) -> tuple[str, str]:
    """(system instruction, user prompt) for one agent turn."""
    context = CONTEXTS[domain]
    meanings = "\n".join(f"- {a.value}: {m}" for a, m in context.actions.items())
    system = "\n".join(
        [
            f"You are {context.persona}, speaking with a caller on the phone.",
            f"Purpose of the call: {context.purpose}",
            *([f"Situation: {situation.facts}"] if situation else []),
            "A separate safety policy listens to each caller answer, including the tone of "
            "their voice, and decides one action. You never decide; you only say what the "
            "chosen action requires, in your own words. What the actions mean here:",
            meanings,
            f"Safety: {SAFETY_RULES}",
            f"Style: {STYLE_RULES}",
            "If the caller sounds distressed or afraid, be gentle and reassuring; if they "
            "sound sarcastic, stay polite and do not take their words at face value.",
        ]
    )
    lines = ["Conversation so far:"]
    lines += [f"{t.role.capitalize()}: {t.text}" for t in history] or ["(none yet)"]
    if history and history[-1].role == "caller":
        sounded = voice_summary(emotion)
        lines.append(f"\nHow the caller's voice sounded on their last answer: {sounded}.")
    if action is not None:
        lines.append(f"Decision for this answer (final): {action.value.upper()}.")
    lines.append(f"\nYour next turn: {task}")
    lines.append("Reply with only the words to speak.")
    return system, "\n".join(lines)


def valid(text: str, expect_question: bool) -> bool:
    """Spoken-length, one question exactly when one is expected, no sensitive requests,
    no promises of safety or outcomes."""
    if not text or len(text) > 320 or len(text.split()) > 55:
        return False
    if SENSITIVE.search(text) and "?" in text:
        return False  # never ask for credentials
    if PROMISES.search(text):
        return False  # never promise safety or an outcome
    questions = text.count("?")
    return questions == 1 and text.rstrip().endswith("?") if expect_question else questions == 0
