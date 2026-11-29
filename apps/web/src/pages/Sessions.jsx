import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../lib/api.js";
import { ActionPill, TopBar, VoiceReading } from "../components/bits.jsx";
import { HandoffIcon, PhoneIcon, TrashIcon } from "../components/Icons.jsx";
import { DOMAIN_LABEL, clock, dateLabel, ms, offset, timeLabel } from "../lib/format.js";

const RANGES = [["1", "Last 24 hours"], ["7", "Last 7 days"], ["30", "Last 30 days"], ["", "All time"]];
const EMPTY_FILTERS = { days: "", action: "", emotion: "", degraded: false };

export default function Sessions() {
  const [filters, setFilters] = useState(EMPTY_FILTERS);
  const [list, setList] = useState(null);
  const [total, setTotal] = useState(null);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const query = new URLSearchParams();
    if (filters.days) query.set("days", filters.days);
    if (filters.action) query.set("action", filters.action);
    if (filters.emotion) query.set("emotion", filters.emotion);
    if (filters.degraded) query.set("degraded", "true");
    api(`/sessions?${query}`)
      .then((rows) => {
        setList(rows);
        if (!query.toString()) setTotal(rows.length);
        setSelected((current) => (rows.some((r) => r.id === current) ? current : rows[0]?.id || null));
      })
      .catch((err) => setError(err.message));
  }, [filters]);

  useEffect(() => {
    if (!selected) { setDetail(null); return; }
    api(`/sessions/${selected}`).then(setDetail).catch((err) => setError(err.message));
  }, [selected]);

  const remove = async () => {
    if (!detail || !window.confirm(`Delete ${detail.code} and its transcripts? This cannot be undone.`)) return;
    await api(`/sessions/${detail.id}`, { method: "DELETE" });
    setList((rows) => rows.filter((r) => r.id !== detail.id));
    setTotal((n) => (n == null ? n : n - 1));
    setSelected(null);
  };

  const set = (key) => (event) => setFilters({ ...filters, [key]: event.target.value });
  const filtered = JSON.stringify(filters) !== JSON.stringify(EMPTY_FILTERS);

  return (
    <>
      <TopBar />
      <div className="page">
        <header className="page-intro">
          <div>
            <h1 className="page-title">Session Records</h1>
            <p className="lede">
              Every live call, turn by turn: what the caller said, how their voice sounded, what
              the agent decided, and how long each step took.
            </p>
          </div>
        </header>
        {error && <p className="error-line">{error}</p>}

        {total === 0 ? (
          <div className="empty card">
            <div className="empty-icon"><PhoneIcon size={22} /></div>
            <h2>No calls yet</h2>
            <p className="muted">Calls made from the call screen are saved here automatically.</p>
            <Link className="btn-dark" to="/"><PhoneIcon /> Start a call</Link>
          </div>
        ) : (
          <div className="sessions-layout">
            <aside className="card sessions-list">
              <div className="filters">
                <label><span>When</span>
                  <select className="select" value={filters.days} onChange={set("days")}>
                    {RANGES.map(([v, l]) => <option key={l} value={v}>{l}</option>)}
                  </select>
                </label>
                <label><span>Decision</span>
                  <select className="select" value={filters.action} onChange={set("action")}>
                    <option value="">Any</option><option>Proceed</option><option>Clarify</option><option>Escalate</option>
                  </select>
                </label>
                <label><span>Main emotion</span>
                  <select className="select" value={filters.emotion} onChange={set("emotion")}>
                    <option value="">Any</option><option>Calm</option><option>Distress</option><option>Fear</option><option>Sarcasm</option>
                  </select>
                </label>
              </div>
              <div className="toggle-row">
                <span title="Turns where the emotion model failed and the agent decided on words alone">
                  Only calls with degraded turns
                </span>
                <button className={`toggle ${filters.degraded ? "on" : ""}`} aria-pressed={filters.degraded}
                  aria-label="Only calls with degraded turns"
                  onClick={() => setFilters({ ...filters, degraded: !filters.degraded })} />
              </div>
              <div className="list-meta">
                <span className="muted small">{list ? `${list.length} call${list.length === 1 ? "" : "s"}` : "Loading…"}</span>
                {filtered && <button className="link-btn" onClick={() => setFilters(EMPTY_FILTERS)}>Clear filters</button>}
              </div>
              <div className="session-items">
                {list && list.length === 0 && <p className="muted small pad">No calls match these filters.</p>}
                {list?.map((row) => (
                  <button key={row.id} className={`session-item ${row.id === selected ? "on" : ""}`}
                    onClick={() => setSelected(row.id)}>
                    <div className="session-item-top">
                      <span className="session-code">{row.code}</span>
                      <ActionPill action={row.final_action} />
                    </div>
                    <div className="session-item-sub">
                      {DOMAIN_LABEL[row.domain]}{row.situation ? ` · ${row.situation}` : ""}
                    </div>
                    <div className="session-item-bottom muted">
                      <span>{dateLabel(row.started_at)}, {timeLabel(row.started_at)}</span>
                      <span>{row.caller_turns} {row.caller_turns === 1 ? "answer" : "answers"} · {clock(row.duration_s)}</span>
                    </div>
                    {row.degraded_turns > 0 && <span className="pill tag">Degraded</span>}
                  </button>
                ))}
              </div>
            </aside>

            <section className="session-detail">
              {detail ? <SessionDetail detail={detail} onDelete={remove} /> : (
                list && list.length > 0 && <p className="muted">Select a call.</p>
              )}
            </section>
          </div>
        )}
      </div>
    </>
  );
}

function SessionDetail({ detail, onDelete }) {
  const caller = detail.turns.filter((t) => t.role === "caller");
  const disagreements = caller.filter((t) => t.baseline_action && t.baseline_action !== policyAction(t)).length;
  const escalated = detail.escalations.length > 0;
  return (
    <>
      <div className="card card-pad">
        <div className="detail-head">
          <div>
            <div className="cell-label">
              {DOMAIN_LABEL[detail.domain]} call{detail.situation ? ` · ${detail.situation}` : ""}
            </div>
            <h2>Session {detail.code}</h2>
          </div>
          <span className="spacer" />
          <button className="btn-ghost danger" onClick={onDelete}><TrashIcon /> Delete</button>
        </div>
        <div className="summary-grid">
          <div><span className="cell-label">Date</span><strong>{dateLabel(detail.started_at)}</strong><span className="muted small">{timeLabel(detail.started_at)}</span></div>
          <div><span className="cell-label">Duration</span><strong className="mono">{clock(detail.duration_s)}</strong><span className="muted small">{detail.status}</span></div>
          <div><span className="cell-label">Caller answers</span><strong>{caller.length}</strong><span className="muted small">main emotion {detail.dominant_emotion || "—"}</span></div>
          <div><span className="cell-label">Outcome</span><strong className={`final ${detail.final_action || ""}`}>{escalated ? "Escalated" : detail.final_action || "—"}</strong>
            <span className="muted small">{disagreements ? `baseline would differ on ${disagreements}` : "baseline agrees"}</span></div>
        </div>
      </div>

      {escalated && detail.escalations.map((event) => (
        <div className="card card-pad handoff" key={event.id}>
          <div className="handoff-title"><HandoffIcon /> <strong>Handed to a human reviewer</strong>
            <span className="pill Escalate">{event.urgency} urgency</span></div>
          <p>{event.reason}</p>
          <p className="muted small">A handoff event was recorded for review. The call itself is not transferred.</p>
        </div>
      ))}

      <div className="card card-pad">
        <h3 className="section-title small-title">Conversation</h3>
        <div className="conversation">
          {detail.turns.map((turn) => (turn.role === "caller"
            ? <CallerTurn key={turn.id} turn={turn} />
            : <AgentTurn key={turn.id} turn={turn} />))}
        </div>
      </div>
    </>
  );
}

// What the emotion-aware policy itself chose (a guardrail may have changed the action taken).
function policyAction(turn) {
  return turn.decision?.agents?.emotion?.action ?? turn.action;
}

function CallerTurn({ turn }) {
  const latency = turn.latency || {};
  const policy = policyAction(turn);
  const guardrail = turn.decision?.guardrail === "clarify_limit";
  const differs = turn.baseline_action && turn.baseline_action !== policy;
  return (
    <div className={`turn caller ${turn.action === "Escalate" ? "alert" : ""}`}>
      <div className="turn-meta">
        <span className="who">Caller</span>
        <span className="mono muted small">{offset(turn.offset_ms)}</span>
        {turn.degraded ? <span className="pill tag" title={turn.ser_error || ""}>Degraded</span> : null}
      </div>
      <div className="turn-body">
        <p className="said">“{turn.text}”</p>
        <div className="turn-evidence">
          <VoiceReading emotion={turn.emotion} />
          <div className="turn-decision">
            <span className="cell-label">Agent decided</span>
            <ActionPill action={turn.action} />
            <span className={`muted small ${differs ? "differs" : ""}`}>
              {differs ? `Baseline would have said ${turn.baseline_action}` : turn.baseline_action ? "Baseline agrees" : ""}
            </span>
            {guardrail && (
              <span className="muted small differs">
                Policy chose {policy} a third time; the guardrail handed the call to a person.
              </span>
            )}
          </div>
        </div>
        <div className="chips timing">
          <span className="chip">ASR {ms(latency.asr)}</span>
          <span className="chip">SER {ms(latency.ser)}</span>
          <span className="chip">policy {ms(latency.policy?.emotion)}</span>
          <span className="chip strong">decision {ms(latency.decision_total)}</span>
        </div>
      </div>
    </div>
  );
}

function AgentTurn({ turn }) {
  return (
    <div className="turn agent">
      <div className="turn-meta">
        <span className="who">Agent</span>
        <span className="mono muted small">{offset(turn.offset_ms)}</span>
        {turn.reply_source && (
          <span className={`source-tag ${turn.reply_source}`}
            title={turn.reply_source === "llm" ? "Worded by the response LLM for the policy's decision" : "LLM unavailable; fixed fallback wording"}>
            {turn.reply_source === "llm" ? "LLM reply" : "Fallback wording"}
          </span>
        )}
      </div>
      <p className="bubble">{turn.text}</p>
    </div>
  );
}
