"""Phrase the agent's reply for an action the policy has already chosen.

The response model only verbalizes the action; it never decides. A Gemini text model writes
one or two sentences under a strict instruction, and the fixed templates in script.py are
used whenever no API key is configured, the call fails, or the text looks off-action.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from services.agent.script import TEMPLATES
from shared.contracts import Action, Domain

API = "https://generativelanguage.googleapis.com/v1beta"

DOMAIN_ROLE = {
    Domain.SUSPICIOUS_TRANSACTION: "a bank's fraud-prevention voice agent",
    Domain.WELFARE_CHECK: "a welfare-check voice agent calling an elderly or vulnerable person",
}

ACTION_RULES = {
    Action.PROCEED: (
        "The decision is PROCEED: briefly acknowledge the answer in one short sentence. Do "
        "not ask a question; the next scripted question is added after your sentence."
    ),
    Action.CLARIFY: (
        "The decision is CLARIFY: ask exactly one gentle follow-up question that checks the "
        "caller's situation or verifies what they just said. Do not approve anything."
    ),
    Action.ESCALATE: (
        "The decision is ESCALATE: calmly tell the caller you are passing this to a human "
        "reviewer now, for their safety. Do not ask questions and do not promise outcomes."
    ),
}


@dataclass(frozen=True)
class Reply:
    text: str
    source: str  # "llm" or "template"


class ReplyWriter:
    def __init__(self, api_key: str = "", model: str = "gemini-flash-latest", timeout_s=6.0):
        self.api_key, self.model, self.timeout_s = api_key, model, timeout_s

    def write(self, domain: Domain, action: Action, agent_question: str, caller: str) -> Reply:
        template = Reply(TEMPLATES[domain][action], "template")
        if not self.api_key:
            return template
        try:
            text = self._generate(domain, action, agent_question, caller)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
            return template
        return Reply(text, "llm") if self._plausible(text, action) else template

    def _generate(self, domain: Domain, action: Action, question: str, caller: str) -> str:
        instruction = (
            f"You are {DOMAIN_ROLE[domain]}. A separate safety policy has already chosen the "
            f"action; you only phrase it. {ACTION_RULES[action]} Reply in plain spoken English, "
            "at most two short sentences, no lists, no emojis, no quotation marks."
        )
        body = {
            "systemInstruction": {"parts": [{"text": instruction}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"Agent asked: {question}\nCaller said: {caller}"}],
                }
            ],
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 80},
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
        return " ".join(p.get("text", "") for p in parts).strip().strip('"')

    @staticmethod
    def _plausible(text: str, action: Action) -> bool:
        """Reject empty or overlong text; only Clarify may (and must) ask a question."""
        if not text or len(text) > 300:
            return False
        return ("?" in text) == (action == Action.CLARIFY)
