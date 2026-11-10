import { useEffect, useState } from "react";
import { api } from "../lib/api.js";
import { ActionPill, EmotionBars, TopBar } from "../components/bits.jsx";
import { HandoffIcon } from "../components/Icons.jsx";
import { DOMAIN_LABEL, clock, dateLabel, ms, offset, timeLabel } from "../lib/format.js";

const RANGES = [["1", "Last 24 hours"], ["7", "Last 7 days"], ["30", "Last 30 days"], ["", "All time"]];

export default function Sessions() {
  const [filters, setFilters] = useState({ days: "7", action: "", emotion: "", degraded: false });
  const [list, setList] = useState(null);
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
    setSelected(null);
  };

  const set = (key) => (event) => setFilters({ ...filters, [key]: event.target.value });

  return (
    <>
      <TopBar />
      <div className="page">
        <div className="eyebrow">Session records</div>
        <hr className="divider" />
        {error && <p className="error-line">{error}</p>}
        <div className="sessions-layout">
          <aside className="card card-pad sessions-list">
            <div className="eyebrow">Sessions</div>
            <div className="filters">
              <label><span>Date range</span>
                <select className="select" value={filters.days} onChange={set("days")}>
                  {RANGES.map(([v, l]) => <option key={l} value={v}>{l}</option>)}
                </select>
              </label>
              <label><span>Action</span>
                <select className="select" value={filters.action} onChange={set("action")}>
                  <option value="">All</option><option>Proceed</option><option>Clarify</option><option>Escalate</option>
                </select>
              </label>
              <label><span>Dominant emotion</span>
                <select className="select" value={filters.emotion} onChange={set("emotion")}>
                  <option value="">All</option><option>Calm</option><option>Distress</option><option>Fear</option><option>Sarcasm</option>
                </select>
              </label>
            </div>
            <div className="toggle-row">
              <span>Degraded turns only</span>
              <button className={`toggle ${filters.degraded ? "on" : ""}`} aria-pressed={filters.degraded}
                aria-label="Degraded turns only" onClick={() => setFilters({ ...filters, degraded: !filters.degraded })} />
            </div>
            <hr className="divider" />
            {list && list.length === 0 && <p className="muted">No sessions available.</p>}
            {list?.map((row) => (
              <button key={row.id} className={`session-item ${row.id === selected ? "on" : ""}`} onClick={() => setSelected(row.id)}>
                <div className="session-item-top">
                  <span className="session-code">{row.code}{row.degraded_turns > 0 && <span className="pill tag">Degraded</span>}</span>
                  <ActionPill action={row.final_action} />
                </div>
                <div className="session-item-bottom muted">
                  <span>{dateLabel(row.started_at)} · {DOMAIN_LABEL[row.domain]}</span>
                  <span>{row.caller_turns} turns</span>
                </div>
              </button>
            ))}
          </aside>

          <section className="session-detail">
            {!detail && list && list.length > 0 && <p className="muted">Select a session.</p>}
            {detail && <SessionDetail detail={detail} onDelete={remove} />}
          </section>
        </div>
      </div>
    </>
  );
}

function SessionDetail({ detail, onDelete }) {
  const callerTurns = detail.turns.filter((t) => t.role === "caller");
  return (
    <>
      <div className="card card-pad">
        <div className="detail-head">
          <h2>Session {detail.code}</h2>
          <ActionPill action={detail.final_action} />
          <span className="spacer" />
          <button className="btn-ghost" onClick={onDelete}>Delete</button>
        </div>
        <hr className="divider" />
        <div className="detail-grid">
          <div><div className="label">Date</div><div className="big">{dateLabel(detail.started_at)}</div><div className="muted small">{timeLabel(detail.started_at)} · {DOMAIN_LABEL[detail.domain]}</div></div>
          <div><div className="label">Total duration</div><div className="big mono">{clock(detail.duration_s)}</div><div className="muted small">{detail.status}</div></div>
          <div><div className="label">Final action</div><div className={`big final ${detail.final_action || ""}`}>{detail.final_action || "—"}</div></div>
        </div>
      </div>

      <div className="card card-pad">
        <div className="eyebrow">Multi-modal turn log ({detail.turns.length} turns · {callerTurns.length} from the caller)</div>
        <hr className="divider" />
        {detail.turns.map((turn) => (turn.role === "caller" ? <CallerTurn key={turn.id} turn={turn} /> : <AgentTurn key={turn.id} turn={turn} />))}
      </div>

      {detail.escalations.map((event) => (
        <div className="card card-pad handoff" key={event.id}>
          <div className="eyebrow handoff-title"><HandoffIcon /> Handoff event</div>
          <hr className="divider" />
          <div className="detail-grid two">
            <div><div className="label">Escalation reason</div><p>{event.reason}</p></div>
            <div><div className="label">Handoff status</div><p>Handoff event emitted · urgency {event.urgency}</p></div>
          </div>
        </div>
      ))}
    </>
  );
}

function CallerTurn({ turn }) {
  const latency = turn.latency || {};
  const escalate = turn.action === "Escalate";
  return (
    <div className="turn">
      <div className="turn-head">
        <span className="chip">Turn {turn.turn_index + 1} · Caller</span>
        <span className="mono muted">{offset(turn.offset_ms)}</span>
        {turn.degraded ? <span className="pill tag">Degraded</span> : null}
        <span className="spacer" />
        {turn.baseline_action && turn.baseline_action !== turn.action && (
          <span className="muted small">baseline would say {turn.baseline_action}</span>
        )}
        <ActionPill action={turn.action} />
      </div>
      <p className={`bubble caller ${escalate ? "alert" : ""}`}>“{turn.text}”</p>
      <div className="inset turn-evidence">
        <EmotionBars emotion={turn.emotion} />
        <div className="chips">
          <span className="chip">ASR: {ms(latency.asr)}</span>
          <span className="chip">SER: {ms(latency.ser)}</span>
          <span className="chip">fusion: {ms(latency.fusion)}</span>
          <span className="chip">policy: {ms(latency.policy?.emotion)}</span>
          <span className="chip">turn: {ms(latency.decision_total)}</span>
          {turn.ser_error && <span className="chip">{turn.ser_error}</span>}
        </div>
      </div>
    </div>
  );
}

function AgentTurn({ turn }) {
  return (
    <div className="turn agent">
      <div className="turn-head">
        <span className="chip">Turn {turn.turn_index + 1} · Agent</span>
        <span className="mono muted">{offset(turn.offset_ms)}</span>
        {turn.reply_source && turn.reply_source !== "script" && <span className="muted small">reply: {turn.reply_source}</span>}
      </div>
      <p className="bubble">“{turn.text}”</p>
    </div>
  );
}
