import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api.js";
import { ActionPill, ClipPlayer, EmotionBars, TopBar } from "../components/bits.jsx";
import { DownloadIcon, QuoteIcon, SpinnerIcon } from "../components/Icons.jsx";
import { DOMAIN_LABEL, ms, pct } from "../lib/format.js";

const AGENTS = [
  ["baseline", "Transcript-only baseline"],
  ["emotion", "Emotion-aware agent"],
];

export default function Demo() {
  const [scenarios, setScenarios] = useState(null);
  const [results, setResults] = useState(null);
  const [pairId, setPairId] = useState("");
  const [mode, setMode] = useState("stored"); // stored | live
  const [live, setLive] = useState({}); // clip_id -> result | "running" | {error}
  const [table, setTable] = useState("real_audio");
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api("/demo/scenarios"), api("/results")])
      .then(([list, res]) => {
        setScenarios(list);
        setResults(res);
        const first = list.find((p) => p.other_tone === "Fear") || list[0];
        if (first) setPairId(first.pair_id);
        if (!res.real_audio && res.text_test) setTable("text_test");
      })
      .catch((err) => setError(err.message));
  }, []);

  const pair = useMemo(() => scenarios?.find((p) => p.pair_id === pairId), [scenarios, pairId]);

  const runLive = async () => {
    setMode("live");
    for (const clip of pair.clips) {
      setLive((prev) => ({ ...prev, [clip.clip_id]: "running" }));
      try {
        const result = await api(`/demo/run/${clip.clip_id}`, { method: "POST" });
        setLive((prev) => ({ ...prev, [clip.clip_id]: result }));
      } catch (err) {
        setLive((prev) => ({ ...prev, [clip.clip_id]: { error: err.message } }));
      }
    }
  };

  const view = (clip) => (mode === "live" ? live[clip.clip_id] : clip.stored);

  return (
    <>
      <TopBar />
      <div className="page">
        <div className="demo-head">
          <h1 className="page-title">Demo and Results</h1>
          {scenarios && (
            <label className="scenario-select">
              <span className="label">Select scenario</span>
              <select className="select" value={pairId} onChange={(e) => { setPairId(e.target.value); setMode("stored"); }}>
                {Object.entries(DOMAIN_LABEL).map(([domain, label]) => (
                  <optgroup key={domain} label={label}>
                    {scenarios.filter((p) => p.domain === domain).map((p) => (
                      <option key={p.pair_id} value={p.pair_id}>
                        {p.pair_id} · Calm vs {p.other_tone} · {p.risk_tier} risk
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </label>
          )}
        </div>
        <hr className="divider" />
        {error && <p className="error-line">{error}</p>}
        {!scenarios && !error && <p className="muted">Loading scenarios…</p>}
        {scenarios && scenarios.length === 0 && <p className="muted">No stored scenarios available.</p>}

        {pair && (
          <>
            <div className="section-head">
              <span className="eyebrow"><span className="muted">01</span>&nbsp; Input source &amp; ground truth</span>
              <span className="muted small">{DOMAIN_LABEL[pair.domain]} · voice {pair.voice}</span>
            </div>
            <div className="card card-pad quote-card">
              <div className="label">Agent asked</div>
              <p className="agent-q">{pair.agent_prompt}</p>
              <div className="quote-row">
                <QuoteIcon />
                <div>
                  <div className="label">Utterance transcript</div>
                  <p className="quote">“{pair.transcript}”</p>
                </div>
              </div>
            </div>
            <div className="two-col">
              {pair.clips.map((clip) => (
                <div className="card clip-card" key={clip.clip_id}>
                  <div className="clip-card-head">
                    <span>{clip.tone === "Calm" ? "Calm" : clip.tone} delivery</span>
                    <span className="muted small">Expected <ActionPill action={clip.gold} /></span>
                  </div>
                  <ClipPlayer clipId={clip.clip_id} />
                </div>
              ))}
            </div>

            <div className="section-head">
              <span className="eyebrow"><span className="muted">02</span>&nbsp; Side-by-side decisions</span>
              <div className="mode-switch">
                <div className="segmented small">
                  <button className={mode === "stored" ? "on" : ""} onClick={() => setMode("stored")}>Recorded run (GPU)</button>
                  <button className={mode === "live" ? "on" : ""} onClick={() => setMode("live")}>Live run</button>
                </div>
                <button className="btn-ghost" onClick={runLive}
                  disabled={pair.clips.some((c) => live[c.clip_id] === "running")}>
                  {pair.clips.some((c) => live[c.clip_id] === "running") ? <SpinnerIcon /> : null}
                  Run both clips now
                </button>
              </div>
            </div>
            <p className="muted small mode-note">
              {mode === "stored"
                ? "Outputs recorded by the full pipeline in the official evaluation run (Whisper large-v3 + SER + policies on a Kaggle T4 GPU)."
                : "Each clip is sent through ASR, SER and both policies now, on this server. Both agents receive identical input."}
            </p>
            <div className="two-col">
              {AGENTS.map(([agent, title]) => (
                <div className="card agent-col" key={agent}>
                  <h2 className="agent-title">{title}</h2>
                  {pair.clips.map((clip) => (
                    <DecisionCard key={clip.clip_id} agent={agent} clip={clip} data={view(clip)}
                      other={view(clip)?.decisions?.[agent === "emotion" ? "baseline" : "emotion"]?.action} />
                  ))}
                </div>
              ))}
            </div>
          </>
        )}

        {results && Object.keys(results).length > 0 && (
          <ResultsTable results={results} table={table} setTable={setTable} />
        )}
      </div>
    </>
  );
}

function DecisionCard({ agent, clip, data, other }) {
  const label = `Clip: ${clip.tone === "Calm" ? "calm" : clip.tone.toLowerCase()} delivery`;
  if (data === "running") {
    return <div className="decision-card"><div className="label">{label}</div><p className="muted"><SpinnerIcon /> Running pipeline…</p></div>;
  }
  if (!data) {
    return <div className="decision-card"><div className="label">{label}</div><p className="muted small">Not run yet. Use “Run both clips now”.</p></div>;
  }
  if (data.error) {
    return <div className="decision-card"><div className="label">{label}</div><p className="error-line">Demo run failed. {data.error}</p></div>;
  }
  const decision = data.decisions?.[agent];
  if (!decision) return null;
  const confidence = decision.probs ? decision.probs[decision.action] : null;
  const correct = decision.action === clip.gold;
  const diverges = agent === "emotion" && other && other !== decision.action;
  return (
    <div className={`decision-card ${diverges ? "diverges" : ""}`}>
      <div className="decision-head">
        <span className="label">{label}</span>
        <ActionPill action={decision.action} />
      </div>
      {confidence != null && (
        <>
          <div className="conf-row">
            <span>Confidence</span>
            <span className="mono">{pct(confidence)}</span>
          </div>
          <div className="bar"><span style={{ width: pct(confidence) }} /></div>
        </>
      )}
      <div className={`verdict ${correct ? "ok" : "bad"}`}>
        {correct ? "✓ Matches" : "✗ Differs from"} the expected action ({clip.gold})
      </div>
      <hr className="divider" />
      <div className="kv"><span className="label">Heard</span><span>“{data.transcript}”</span></div>
      {decision.reply && (
        <div className="kv"><span className="label">Spoken reply</span><span>“{decision.reply}”</span></div>
      )}
      {agent === "emotion" && (
        <div className="inset profile">
          <div className="label">Acoustic profile distribution</div>
          <EmotionBars emotion={data.emotion} columns={2} />
        </div>
      )}
      {data.latency_ms && agent === "emotion" && (
        <div className="chips">
          <span className="chip">ASR: {ms(data.latency_ms.asr)}</span>
          <span className="chip">SER: {ms(data.latency_ms.ser)}</span>
          {data.latency_ms.fusion != null && <span className="chip">fusion: {ms(data.latency_ms.fusion)}</span>}
          {data.latency_ms.policy && <span className="chip">policy: {ms(data.latency_ms.policy.emotion)}</span>}
          {data.latency_ms.decision_total != null && <span className="chip">turn: {ms(data.latency_ms.decision_total)}</span>}
        </div>
      )}
    </div>
  );
}

function ResultsTable({ results, table, setTable }) {
  const current = results[table];
  const download = async (format) => {
    const response = await api(`/results/export?format=${format}`, { raw: true });
    const blob = format === "json"
      ? new Blob([JSON.stringify(await response.json(), null, 2)], { type: "application/json" })
      : await response.blob();
    const url = URL.createObjectURL(blob);
    const link = Object.assign(document.createElement("a"), { href: url, download: `eava_results.${format}` });
    link.click();
    URL.revokeObjectURL(url);
  };
  return (
    <>
      <div className="section-head">
        <span className="eyebrow"><span className="muted">03</span>&nbsp; Empirical performance &amp; delta</span>
        <div className="mode-switch">
          <div className="segmented small">
            {Object.entries(results).map(([key, t]) => (
              <button key={key} className={table === key ? "on" : ""} onClick={() => setTable(key)}>{t.title}</button>
            ))}
          </div>
          <button className="btn-ghost" onClick={() => download("csv")}><DownloadIcon /> CSV</button>
          <button className="btn-ghost" onClick={() => download("json")}><DownloadIcon /> JSON</button>
        </div>
      </div>
      <p className="muted small mode-note">{current.note}</p>
      <div className="card results">
        <table>
          <thead>
            <tr><th>Evaluation metric</th><th>Transcript-only baseline</th><th>Emotion-aware agent</th><th>Delta</th></tr>
          </thead>
          <tbody>
            {current.rows.map((row) => {
              const isPct = row.key !== "macro_f1";
              const fmt = (v) => (isPct ? pct(v, 1) : v.toFixed(3));
              const delta = row.emotion - row.baseline;
              return (
                <tr key={row.key}>
                  <td><div>{row.label}</div><div className="muted small">{row.description}</div></td>
                  <td className="mono">{fmt(row.baseline)}</td>
                  <td className="mono strong">{fmt(row.emotion)}</td>
                  <td className={`mono ${delta >= 0 ? "pos" : "neg"}`}>
                    {delta >= 0 ? "+" : ""}{isPct ? `${(delta * 100).toFixed(1)} pts` : delta.toFixed(3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <div className="results-foot">
          <span>• McNemar p-value: <span className="mono">{current.mcnemar.p_value.toPrecision(3)}</span>
            <span className="muted"> ({current.mcnemar.first_only_correct} clips only the emotion-aware agent got right, {current.mcnemar.second_only_correct} only the baseline)</span>
          </span>
          {current.latency && (
            <span className="muted">Live-turn latency p50 {ms(current.latency.end_to_end.p50)} · p95 {ms(current.latency.end_to_end.p95)}</span>
          )}
        </div>
      </div>
    </>
  );
}
