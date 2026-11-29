"""What the agent does after the policy decided on a caller answer: the guardrail, the
interview's progress, and the reply's wording.

One function, used by the API server (models on this machine) and by the GPU worker (whole
turn in one request), so both follow the same rules.
"""

import time
from dataclasses import asdict, dataclass

from services.agent.replies import AgentWriter, Turn
from services.agent.script import Situation
from shared.contracts import Action, Domain


@dataclass(frozen=True)
class CallState:
    """The call's progress before this answer."""

    situation: Situation
    step: int  # index of the goal the caller was just asked about
    clarify_count: int  # Clarify turns in a row on that goal
    max_clarify: int
    history: tuple[Turn, ...]  # the conversation before this answer


@dataclass(frozen=True)
class TurnPlan:
    policy_action: str  # what the emotion-aware policy chose
    action: str  # what the agent does (the guardrail may turn Clarify into Escalate)
    guardrail: str | None
    step: int  # goal index after this turn
    clarify_count: int
    done: bool
    text: str
    reply_source: str  # "llm" or "template"
    reply_ms: int  # time to word the reply (LLM, or fallback after its deadline)
    reply_error: str | None  # why the fallback wording was used, if it was

    def to_dict(self) -> dict:
        return asdict(self)


def plan_turn(
    writer: AgentWriter, domain: Domain, state: CallState, analysis: dict
) -> TurnPlan:
    """Decide what happens after the caller's answer and word the agent's reply."""
    policy_action = Action(analysis["decisions"]["emotion"]["action"])
    # The policy sees one question and answer at a time, so it cannot tell it is repeating
    # itself. After max_clarify Clarify turns on the same question, a person takes over.
    clarify_count = state.clarify_count + 1 if policy_action == Action.CLARIFY else 0
    guardrail = policy_action == Action.CLARIFY and clarify_count > state.max_clarify
    action = Action.ESCALATE if guardrail else policy_action

    goals, step = state.situation.goals, state.step
    current = goals[step] if step < len(goals) else None
    upcoming = goals[step + 1] if action == Action.PROCEED and step + 1 < len(goals) else None
    if action == Action.PROCEED:
        step += 1
    done = action == Action.ESCALATE or (action == Action.PROCEED and upcoming is None)
    history = [*state.history, Turn("caller", analysis["transcript"])]
    started = time.perf_counter()
    reply = writer.reply(
        domain,
        action,
        history,
        analysis["emotion"],
        current=current,
        upcoming=upcoming,
        final=done and action == Action.PROCEED,
        situation=state.situation,
    )
    return TurnPlan(
        policy_action=policy_action.value,
        action=action.value,
        guardrail="clarify_limit" if guardrail else None,
        step=step,
        clarify_count=0 if guardrail else clarify_count,
        done=done,
        text=reply.text,
        reply_source=reply.source,
        reply_ms=round((time.perf_counter() - started) * 1000),
        reply_error=writer.last_error if reply.source == "template" else None,
    )
