import { useLocation, useNavigate } from "react-router-dom";
import { PhoneIcon } from "../components/Icons.jsx";
import { clock } from "../lib/format.js";
import { TeamLink } from "../components/CallPanels.jsx";
import AgentCard from "../components/AgentCard.jsx";

export default function CallEnded() {
  const navigate = useNavigate();
  const { state } = useLocation();
  const duration = state?.duration_s ?? 0;
  const handedOff = Boolean(state?.escalated);
  const agent = state?.situation?.agent;
  return (
    <div className="lobby">
      <header className="lobby-bar">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <TeamLink />
      </header>

      <main className="lobby-main ended">
        <section className="lobby-intro">
          <h1 className="lobby-title">{handedOff ? "A person will take it from here." : "Call ended."}</h1>
          <p className="lobby-sub">
            {handedOff
              ? "The agent passed your call to a human reviewer, who will follow up with you."
              : "Thank you for talking with the agent."}
          </p>
          <AgentCard agent={agent} state="ended" note="Call ended" />
        </section>

        <section className="lobby-panel matte-soft" aria-label="Call summary">
          <dl className="summary">
            <div>
              <dt>Duration</dt>
              <dd className="mono">{clock(duration)}</dd>
            </div>
            <div>
              <dt>Outcome</dt>
              <dd>{handedOff ? "Handed to a person" : "Completed by the agent"}</dd>
            </div>
            {state?.situation?.title && (
              <div>
                <dt>Situation</dt>
                <dd>{state.situation.title}</dd>
              </div>
            )}
            {state?.code && (
              <div>
                <dt>Call reference</dt>
                <dd className="mono">{state.code}</dd>
              </div>
            )}
          </dl>
          <div className="lobby-action">
            <button className="start-call" onClick={() => navigate("/")}>
              <PhoneIcon size={18} /> Start another call
            </button>
            <p className="lobby-note">The team can review this call, turn by turn, in Session Records.</p>
          </div>
        </section>
      </main>
    </div>
  );
}
