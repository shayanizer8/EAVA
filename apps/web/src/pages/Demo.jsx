import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api.js";
import { ActionPill, ClipPlayer, TopBar, VoiceReading } from "../components/bits.jsx";
import {
  BoltIcon, CheckIcon, ChevronIcon, CrossIcon, DownloadIcon, SpinnerIcon,
} from "../components/Icons.jsx";
import { DOMAIN_LABEL, ms, pct } from "../lib/format.js";

const TONE_ADJ = { Calm: "Calm", Fear: "Fearful", Distress: "Distressed", Sarcasm: "Sarcastic" };

function isShowcase(pair) {
  // Emotion-aware agent right on both clips, baseline wrong on at least one.
  const ok = (agent) => pair.clips.every((c) => c.stored?.decisions?.[agent]?.action === c.gold);
  return ok("emotion") && !ok("baseline");
}

// Where a live run happened, in words, e.g. "Modal GPU (NVIDIA L4)".
function liveWhere(run) {
  if (!run) return "this machine";
  const device = run.device && run.device !== "cuda" ? run.device : null;
  if (run.served_by === "remote") return `Modal GPU${device ? ` (${device})` : ""}`;
  if (run.served_by === "local-fallback") return "this laptop (GPU worker unreachable)";
  return device === "CPU" || !device ? "this laptop (CPU)" : `this machine (${device})`;
}

function clockTime(iso) {
  return iso ? new Date(iso).toLocaleTimeString("en-GB") : "";
}

const RECORDED_KEY = "eava_show_recorded";
function recordedDefault() {
  try { return localStorage.getItem(RECORDED_KEY) !== "off"; } catch { return true; }
}

function short(text, n = 58) {
  return text.length > n ? `${text.slice(0, n - 1)}…` : text;
}

export default function Demo() {
  const [scenarios, setScenarios] = useState(null);
  const [results, setResults] = useState(null);
  const [domain, setDomain] = useState("SuspiciousTransaction");
  const [pairId, setPairId] = useState("");
  const [live, setLive] = useState({}); // clip_id -> result | "running" | { error }
  const [error, setError] = useState("");
  // Off: start blank and show only what is run live now (no recorded decisions or stars).
  const [showRecorded, setShowRecorded] = useState(recordedDefault);
  const toggleRecorded = () => {
    const next = !showRecorded;
    setShowRecorded(next);
    try { localStorage.setItem(RECORDED_KEY, next ? "on" : "off"); } catch { /* not remembered */ }
  };
  const recorded = results?.real_audio?.recorded;
  const star = (p) => showRecorded && isShowcase(p);

  useEffect(() => {
    Promise.all([api("/demo/scenarios"), api("/results")])
      .then(([list, res]) => {
        setScenarios(list);
        setResults(res);
        const first = (recordedDefault() && list.find(isShowcase)) || list[0];
        if (first) { setDomain(first.domain); setPairId(first.pair_id); }
      })
      .catch((err) => setError(err.message));
  }, []);

  const inDomain = useMemo(
    () => (scenarios || []).filter((p) => p.domain === domain),
    [scenarios, domain],
  );
  const index = inDomain.findIndex((p) => p.pair_id === pairId);
  const pair = inDomain[index];

  const choose = (id) => setPairId(id);
  const step = (delta) => {
    if (!inDomain.length) return;
    const next = inDomain[(index + delta + inDomain.length) % inDomain.length];
    choose(next.pair_id);
  };
  const switchDomain = (value) => {
    setDomain(value);
    const list = scenarios.filter((p) => p.domain === value);
    setPairId(((showRecorded && list.find(isShowcase)) || list[0])?.pair_id || "");
  };

  const running = pair?.clips.some((c) => live[c.clip_id] === "running");
  const hasLive = pair?.clips.every((c) => live[c.clip_id] && live[c.clip_id] !== "running");

  const runLive = async () => {
    const pending = Object.fromEntries(pair.clips.map((c) => [c.clip_id, "running"]));
    setLive((prev) => ({ ...prev, ...pending }));
    for (const clip of pair.clips) {
      try {
        const result = await api(`/demo/run/${clip.clip_id}`, { method: "POST" });
        setLive((prev) => ({ ...prev, [clip.clip_id]: result }));
      } catch (err) {
        setLive((prev) => ({ ...prev, [clip.clip_id]: { error: err.message } }));
      }
    }
  };

  return (
    <>
      <TopBar />
      <div className="page">
        <header className="page-intro">
          <div>
            <h1 className="page-title">Demo and Results</h1>
            <p className="lede">
              The same sentence, spoken in two voices. The baseline reads only the words; the
              emotion-aware agent also hears how they were said.
            </p>
          </div>
        </header>

        {error && <p className="error-line">{error}</p>}
        {!scenarios && !error && <p className="muted">Loading scenarios…</p>}

        {scenarios && (
          <>
            <div className="picker card">
              <div className="segmented small" role="tablist" aria-label="Scenario domain">
                {Object.entries(DOMAIN_LABEL).map(([value, label]) => (
                  <button key={value} role="tab" aria-selected={domain === value}
                    className={domain === value ? "on" : ""} onClick={() => switchDomain(value)}>
                    {label}
                  </button>
                ))}
              </div>
              <select className="select picker-select" value={pairId} aria-label="Scenario"
                onChange={(e) => choose(e.target.value)}>
                {inDomain.map((p) => (
                  <option key={p.pair_id} value={p.pair_id}>
                    {star(p) ? "★ " : ""}{p.pair_id} · Calm vs {p.other_tone} · “{short(p.transcript)}”
                  </option>
                ))}
              </select>
              <div className="stepper-nav">
                <button className="nav-btn" onClick={() => step(-1)} aria-label="Previous scenario"><ChevronIcon dir="left" /></button>
                <span className="mono muted">{index + 1} / {inDomain.length}</span>
                <button className="nav-btn" onClick={() => step(1)} aria-label="Next scenario"><ChevronIcon /></button>
              </div>
            </div>
            <div className="hint-row">
              <p className="hint">
                {showRecorded
                  ? "★ marks scenarios where, in the recorded evaluation, the emotion-aware agent got both voices right and the baseline missed at least one."
                  : "Recorded results are hidden: decisions appear only when you run a scenario live."}
              </p>
              <label className="switch-label">
                <button className={`toggle ${showRecorded ? "on" : ""}`} onClick={toggleRecorded}
                  aria-pressed={showRecorded} aria-label="Show recorded results" />
                Show recorded results
              </label>
            </div>
          </>
        )}

        {pair && (
          <>
            <section className="scenario card card-pad" key={pair.pair_id}>
              <div className="dialogue">
                <div className="line agent-line">
                  <span className="speaker">Agent asks</span>
                  <p>{pair.agent_prompt}</p>
                </div>
                <div className="line caller-line">
                  <span className="speaker">Caller answers</span>
                  <p className="quote">“{pair.transcript}”</p>
                </div>
              </div>
              <div className="scenario-tags">
                <span className="chip">{DOMAIN_LABEL[pair.domain]}</span>
                <span className="chip">{pair.risk_tier} risk</span>
                <span className="chip">Voice: {pair.voice}</span>
              </div>
            </section>

            <div className="section-head">
              <h2 className="section-title">How each agent decided</h2>
              <div className="head-actions">
                <span className={`source ${hasLive ? "live" : ""}`}>
                  <span className="source-dot" />
                  {hasLive
                    ? `Live run · ${liveWhere(live[pair.clips[0].clip_id]?.run)} · ${clockTime(live[pair.clips[0].clip_id]?.run?.ran_at)}`
                    : showRecorded
                      ? `Recorded evaluation · ${recorded?.device || "saved run"}${recorded?.asr ? ` · Whisper ${recorded.asr}` : ""}`
                      : "Not run yet"}
                </span>
                <button className="btn-dark" onClick={runLive} disabled={running}>
                  {running ? <SpinnerIcon /> : <BoltIcon />}
                  {running ? "Running pipeline…" : hasLive ? "Run again" : "Run live now"}
                </button>
              </div>
            </div>

            <div className="compare card">
              <div className="compare-row compare-head">
                <span>Voice clip</span>
                <span>Expected</span>
                <span>Transcript-only baseline</span>
                <span>Emotion-aware agent</span>
              </div>
              {pair.clips.map((clip) => (
                <ClipRow key={clip.clip_id} clip={clip}
                  data={live[clip.clip_id] ?? (showRecorded ? clip.stored : null)} />
              ))}
              <Takeaway pair={pair} live={live} showRecorded={showRecorded} />
            </div>
          </>
        )}

        {results && Object.keys(results).length > 0 && <Results results={results} />}
      </div>
    </>
  );
}

function ClipRow({ clip, data }) {
  const tone = TONE_ADJ[clip.tone] || clip.tone;
  const busy = data === "running";
  const failed = data && data.error;
  const ready = data && !busy && !failed;
  const baseline = ready ? data.decisions.baseline : null;
  const emotion = ready ? data.decisions.emotion : null;
  const differs = baseline && emotion && baseline.action !== emotion.action;
  return (
    <div className="compare-row">
      <div className="cell voice-cell">
        <div className="cell-title">{tone} voice</div>
        <ClipPlayer clipId={clip.clip_id} />
        {busy && <p className="muted small"><SpinnerIcon /> Running the full pipeline on this clip…</p>}
        {!data && <p className="muted small">Not run yet. Press “Run live now”.</p>}
        {failed && <p className="error-line small">Demo run failed. {data.error}</p>}
        {ready && (
          <>
            <VoiceReading emotion={data.emotion} />
            <p className="heard"><span className="muted">Whisper heard</span> “{data.transcript}”</p>
            {data.latency_ms?.decision_total != null && (
              <div className="chips">
                <span className="chip">ASR {ms(data.latency_ms.asr)}</span>
                <span className="chip">SER {ms(data.latency_ms.ser)}</span>
                <span className="chip">policy {ms(data.latency_ms.policy?.emotion)}</span>
                <span className="chip strong">decision {ms(data.latency_ms.decision_total)}</span>
                {data.decisions?.emotion?.reply_ms != null && (
                  <span className="chip">LLM reply {ms(data.decisions.emotion.reply_ms)}</span>
                )}
                {data.latency_ms.round_trip != null && (
                  <span className="chip">to GPU and back {ms(data.latency_ms.round_trip)}</span>
                )}
              </div>
            )}
            {data.run && (
              <p className="muted small run-proof">
                Ran live at {clockTime(data.run.ran_at)} on {liveWhere(data.run)}
                {data.run.asr ? ` with Whisper ${data.run.asr}` : ""}.
              </p>
            )}
          </>
        )}
      </div>
      <div className="cell expected-cell">
        <span className="cell-label">Expected</span>
        <ActionPill action={clip.gold} />
      </div>
      <Decision label="Baseline" decision={baseline} gold={clip.gold} busy={busy} />
      <Decision label="Emotion-aware" decision={emotion} gold={clip.gold} busy={busy} highlight={differs} />
    </div>
  );
}

function Decision({ label, decision, gold, busy, highlight }) {
  if (busy) return <div className="cell decision-cell"><span className="cell-label">{label}</span><span className="skeleton" /></div>;
  if (!decision) return <div className="cell decision-cell"><span className="cell-label">{label}</span><span className="muted">—</span></div>;
  const correct = decision.action === gold;
  const confidence = decision.probs ? decision.probs[decision.action] : null;
  return (
    <div className={`cell decision-cell ${highlight ? "changed" : ""}`}>
      <span className="cell-label">{label}</span>
      <div className="decision-main">
        <ActionPill action={decision.action} />
        <span className={`mark ${correct ? "ok" : "bad"}`} title={correct ? "Matches the expected action" : "Differs from the expected action"}>
          {correct ? <CheckIcon /> : <CrossIcon />}
          {correct ? "Correct" : "Wrong"}
        </span>
      </div>
      {confidence != null && (
        <div className="confidence">
          <div className="bar"><span style={{ width: pct(confidence) }} /></div>
          <span className="mono muted small">{pct(confidence)} sure</span>
        </div>
      )}
      {decision.reply && (
        <div className="reply">
          <span className="reply-source">
            {decision.reply_source === "llm"
              ? "Agent would say · written by the LLM just now"
              : "Agent would say · fallback wording (LLM too slow)"}
          </span>
          “{decision.reply}”
        </div>
      )}
    </div>
  );
}

function Takeaway({ pair, live, showRecorded }) {
  const views = pair.clips.map((c) => {
    const d = live[c.clip_id];
    return d && d !== "running" && !d.error ? d : showRecorded ? c.stored : null;
  });
  if (views.some((v) => !v)) return null;
  const score = (agent) => pair.clips.filter((c, i) => views[i].decisions[agent].action === c.gold).length;
  const e = score("emotion"), b = score("baseline");
  const baselineSame = views[0].decisions.baseline.action === views[1].decisions.baseline.action;
  const emotionChanged = views[0].decisions.emotion.action !== views[1].decisions.emotion.action;
  let message;
  if (e > b && baselineSame && emotionChanged) {
    message = "The words are identical, so the baseline gives both voices the same answer. The emotion-aware agent hears the difference and changes its decision.";
  } else if (e > b) {
    message = "The emotion-aware agent uses the tone of voice to get more of these right.";
  } else if (e === b) {
    message = "Both agents score the same here; in this pair the words alone carry enough information.";
  } else {
    message = "Here the baseline does better: the emotion reading pushed the agent the wrong way. Not every case is a win.";
  }
  return (
    <div className="takeaway">
      <div className="score">
        <span><strong>{e}/2</strong> emotion-aware</span>
        <span className="muted">vs</span>
        <span><strong>{b}/2</strong> baseline</span>
      </div>
      <p>{message}</p>
    </div>
  );
}

function Results({ results }) {
  const keys = Object.keys(results);
  const [table, setTable] = useState(keys.includes("real_audio") ? "real_audio" : keys[0]);
  const current = results[table];
  const row = (key) => current.rows.find((r) => r.key === key);
  const accuracy = row("accuracy"), paired = row("paired");
  const p = current.mcnemar.p_value;
  const rec = current.recorded;

  const download = async (format) => {
    const response = await api(`/results/export?format=${format}`, { raw: true });
    const blob = format === "json"
      ? new Blob([JSON.stringify(await response.json(), null, 2)], { type: "application/json" })
      : await response.blob();
    const url = URL.createObjectURL(blob);
    Object.assign(document.createElement("a"), { href: url, download: `eava_results.${format}` }).click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="results-section">
      <div className="section-head">
        <div>
          <h2 className="section-title">Overall results</h2>
          <p className="muted small section-sub">Scores over every test clip, not just the scenario above.</p>
        </div>
        <div className="head-actions">
          <div className="segmented small" role="tablist" aria-label="Test set">
            {keys.map((key) => (
              <button key={key} role="tab" aria-selected={table === key}
                className={table === key ? "on" : ""} onClick={() => setTable(key)}>
                {key === "real_audio" ? "Real voice clips" : "Text test set"}
              </button>
            ))}
          </div>
          <button className="btn-ghost" onClick={() => download("csv")}><DownloadIcon /> CSV</button>
          <button className="btn-ghost" onClick={() => download("json")}><DownloadIcon /> JSON</button>
        </div>
      </div>
      <p className="muted small section-note">
        {table === "real_audio"
          ? `${current.examples} voice clips (${current.examples / 2} scenarios, each in a calm and an emotional voice), run through the full pipeline${rec ? ` (Whisper ${rec.asr}, emotion model, both agents) on ${rec.device}` : ""}. Scored against the corrected labels.`
          : `${current.examples} written test cases with simulated emotion scores and no audio (the held-out test split), scored against the corrected labels.`}
      </p>

      <div className="stats">
        <Stat label="Correct decisions" baseline={accuracy.baseline} emotion={accuracy.emotion}
          caption="Share of clips where the agent chose the expected action." />
        <Stat label="Both voices right" baseline={paired.baseline} emotion={paired.emotion}
          caption="Pairs where the calm and the emotional clip were both handled correctly." />
        <div className="stat card">
          <span className="cell-label">Is the gain real?</span>
          <div className="stat-big">{p < 0.05 ? "Yes" : "Not yet"}</div>
          <p className="muted small">
            McNemar test p = <span className="mono">{p.toPrecision(2)}</span>
            {p < 0.05 ? " (below 0.05)" : ""}. The emotion-aware agent was right on{" "}
            {current.mcnemar.first_only_correct} clips the baseline missed; the reverse happened{" "}
            {current.mcnemar.second_only_correct} times.
          </p>
        </div>
      </div>

      <div className="card results">
        <table>
          <thead>
            <tr><th>Metric</th><th>Baseline</th><th>Emotion-aware</th><th>Change</th></tr>
          </thead>
          <tbody>
            {current.rows.map((r) => {
              const isPct = r.key !== "macro_f1";
              const fmt = (v) => (isPct ? pct(v, 1) : v.toFixed(3));
              const delta = r.emotion - r.baseline;
              return (
                <tr key={r.key}>
                  <td><div>{r.label}</div><div className="muted small">{r.description}</div></td>
                  <td className="mono">{fmt(r.baseline)}</td>
                  <td className="mono strong">{fmt(r.emotion)}</td>
                  <td className={`mono ${delta >= 0 ? "pos" : "neg"}`}>
                    {delta >= 0 ? "+" : "−"}{isPct ? `${Math.abs(delta * 100).toFixed(1)} pts` : Math.abs(delta).toFixed(3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {current.latency && (
          <div className="results-foot muted">
            Decision time per turn on {rec?.device || "the evaluation hardware"}: {ms(current.latency.end_to_end.p50)} typical,{" "}
            {ms(current.latency.end_to_end.p95)} at the 95th percentile.
          </div>
        )}
      </div>
    </section>
  );
}

function Stat({ label, baseline, emotion, caption }) {
  const delta = (emotion - baseline) * 100;
  return (
    <div className="stat card">
      <span className="cell-label">{label}</span>
      <div className="stat-compare">
        <div><span className="stat-num muted">{pct(baseline, 1)}</span><span className="stat-who">Baseline</span></div>
        <ChevronIcon />
        <div><span className="stat-num">{pct(emotion, 1)}</span><span className="stat-who">Emotion-aware</span></div>
      </div>
      <div className="stat-bars">
        <div className="bar muted-bar"><span style={{ width: pct(baseline) }} /></div>
        <div className="bar"><span style={{ width: pct(emotion) }} /></div>
      </div>
      <p className="muted small"><strong className="pos-text">+{delta.toFixed(1)} pts.</strong> {caption}</p>
    </div>
  );
}
