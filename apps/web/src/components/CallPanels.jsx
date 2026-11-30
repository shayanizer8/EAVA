import { useState } from "react";
import { Link } from "react-router-dom";
import { ChevronIcon } from "./Icons.jsx";
import { ActionPill, VoiceReading } from "./bits.jsx";
import { session } from "../lib/api.js";
import { pct } from "../lib/format.js";

// Who the person playing the caller is, and lines they can try. The strip version (live
// call) folds away behind its header; the choice is remembered in this browser.
const ROLE_KEY = "eava_role_open";
function roleOpenDefault() {
  try { return localStorage.getItem(ROLE_KEY) !== "closed"; } catch { return true; }
}

function CallerDetails({ situation }) {
  return (
    <>
      <p className="caller-role">{situation.caller_role}</p>
      <div className="try-lines">
        {situation.try_lines.map(({ hint, line }) => (
          <div key={line} className="try-line">
            <span className="muted small">{hint}</span>
            <q>{line}</q>
          </div>
        ))}
      </div>
    </>
  );
}

export function CallerCard({ situation, compact = false, strip = false }) {
  const [open, setOpen] = useState(roleOpenDefault);
  if (!situation) return null;
  if (!strip) {
    return (
      <section className={`caller-card ${compact ? "compact" : ""}`} aria-label="Your role">
        <div className="label">Your role · {situation.title}</div>
        <CallerDetails situation={situation} />
      </section>
    );
  }
  const toggle = () => {
    const next = !open;
    setOpen(next);
    try { localStorage.setItem(ROLE_KEY, next ? "open" : "closed"); } catch { /* not remembered */ }
  };
  return (
    <section className={`caller-card strip ${open ? "open" : "closed"}`} aria-label="Your role">
      <button className="caller-toggle" onClick={toggle} aria-expanded={open} aria-controls="caller-details">
        <span className="label">Your role · {situation.title}</span>
        <span className="caller-toggle-hint">
          {open ? "Hide" : "Show"}
          <ChevronIcon size={16} dir={open ? "down" : "up"} />
        </span>
      </button>
      {open && (
        <div className="caller-details" id="caller-details">
          <CallerDetails situation={situation} />
        </div>
      )}
    </section>
  );
}

const SHORT = { Proceed: "P", Clarify: "C", Escalate: "E" };

function Decision({ who, note, decision, acted }) {
  const action = decision?.action;
  const confidence = action ? decision?.probs?.[action] : null;
  return (
    <div className={`ev-decision ${acted ? "acted" : ""}`}>
      <div>
        <div className="ev-who">{who}</div>
        <div className="muted small">{note}</div>
      </div>
      <div className="ev-action">
        <ActionPill action={action} />
        {confidence != null && <span className="mono muted small">{pct(confidence)}</span>}
      </div>
    </div>
  );
}

// After each caller turn: what was heard, how the voice sounded, and what the emotion-aware
// agent and the words-only baseline decided on that same input.
export function EvidencePanel({ turns, thinking }) {
  const latest = turns[turns.length - 1];
  const earlier = turns.slice(0, -1).reverse().slice(0, 4); // the panel never scrolls
  return (
    <section className="evidence card" aria-label="How the agent decided" aria-live="polite">
      <div className="ev-head">
        <span className="label">How the agent decided</span>
        {latest && <span className="muted small">Turn {turns.length}</span>}
      </div>

      {thinking && <p className="ev-wait muted">Listening to your words and your voice…</p>}
      {!thinking && !latest && (
        <p className="ev-wait muted">Answer the agent. Each answer is shown here with the decision it led to.</p>
      )}

      {latest && !thinking && (
        <>
          <div className="ev-said">
            <span className="muted small">You said</span>
            <q>{latest.transcript}</q>
          </div>
          <VoiceReading emotion={latest.emotion} />
          {latest.degraded && (
            <p className="muted small">Voice emotion unavailable: decided on the words alone.</p>
          )}
          <div className="ev-decisions">
            <Decision
              who="Emotion-aware agent"
              note="Words + voice · acts on the call"
              decision={latest.decisions.emotion}
              acted
            />
            {latest.decisions.baseline && (
              <Decision
                who="Words-only baseline"
                note="Same words, no voice · not used"
                decision={latest.decisions.baseline}
              />
            )}
          </div>
          <Verdict turn={latest} />
          {latest.latency?.decision_total != null && (
            <p className="muted small mono">
              Decided in {(latest.latency.decision_total / 1000).toFixed(1)} s
            </p>
          )}
        </>
      )}

      {earlier.length > 0 && (
        <div className="ev-history">
          <div className="label">Earlier turns</div>
          {earlier.map((t, i) => (
            <div key={turns.length - 1 - i} className="ev-row">
              <span className="mono muted">{turns.length - 1 - i}</span>
              <span className="ev-row-text">{t.transcript}</span>
              <span className="mono small" title="Emotion-aware / baseline">
                {SHORT[t.decisions.emotion?.action]} / {SHORT[t.decisions.baseline?.action] ?? "–"}
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function Verdict({ turn }) {
  if (turn.guardrail === "clarify_limit") {
    return (
      <div className="ev-verdict hot">
        The agent asked for clarification three times on the same question, so a person takes
        over (guardrail): <strong>Escalate</strong>.
      </div>
    );
  }
  const emotion = turn.decisions.emotion?.action;
  const baseline = turn.decisions.baseline?.action;
  if (!baseline) return null;
  if (emotion !== baseline) {
    return (
      <div className="ev-verdict changed">
        <strong>The voice changed the decision:</strong> from the words alone the agent would
        have chosen {baseline}.
      </div>
    );
  }
  return <div className="ev-verdict">Same decision with or without the voice.</div>;
}

// Header link from the caller screens to the research screens: sign in, or go straight there.
export function TeamLink() {
  const signedIn = Boolean(session.token());
  return (
    <Link className="team-link" to={signedIn ? "/demo" : "/login"}>
      {signedIn ? "Research screens" : "Team sign in"}
    </Link>
  );
}
