import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api.js";
import { requestMicrophone } from "../lib/voice.js";
import { MicIcon, SpinnerIcon } from "../components/Icons.jsx";
import { TeamLink } from "../components/CallPanels.jsx";
import AgentCard from "../components/AgentCard.jsx";
import { DOMAIN_LABEL } from "../lib/format.js";

const RANDOM = "random";
const DOMAINS = Object.keys(DOMAIN_LABEL);

export default function StartCall() {
  const navigate = useNavigate();
  const [domain, setDomain] = useState(DOMAINS[0]);
  const [situations, setSituations] = useState(null); // { domain: [situation, ...] }
  const [picked, setPicked] = useState({}); // domain -> situation id or "random"
  const [status, setStatus] = useState(null); // null | "starting" | "mic" | "connect"

  useEffect(() => {
    api("/situations").then(setSituations).catch(() => setSituations({}));
  }, []);

  const options = situations?.[domain] || [];
  const choice = picked[domain] ?? options[0]?.id ?? null;
  const selected = options.find((s) => s.id === choice);
  const agent = options[0]?.agent;

  const start = async () => {
    setStatus("starting");
    try {
      const stream = await requestMicrophone();
      stream.getTracks().forEach((track) => track.stop()); // permission granted; the call reopens it
    } catch {
      setStatus("mic");
      return;
    }
    try {
      const call = await api("/calls", {
        method: "POST",
        body: { domain, consent: true, situation: choice },
      });
      sessionStorage.setItem("eava_call", JSON.stringify({ ...call, domain, startedAt: Date.now() }));
      navigate("/call");
    } catch {
      setStatus("connect");
    }
  };

  return (
    <div className="lobby">
      <header className="lobby-bar">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <TeamLink />
      </header>

      <main className="lobby-main">
        <section className="lobby-intro">
          <h1 className="lobby-title">Talk to the agent. It listens to how you say it, too.</h1>
          <p className="lobby-sub">
            The agent decides what to do from your words and the tone of your voice, then
            answers out loud.
          </p>
          <AgentCard agent={agent} state="idle" note={status === "starting" ? "Connecting" : "Ready when you are"} />
        </section>

        <section className="lobby-panel matte-soft" aria-label="Set up the call">
          <div className="domain-switch" role="radiogroup" aria-label="Kind of call"
            style={{ "--index": DOMAINS.indexOf(domain) }}>
            <span className="domain-thumb" aria-hidden="true" />
            {DOMAINS.map((value) => (
              <button
                key={value}
                role="radio"
                aria-checked={domain === value}
                className={domain === value ? "on" : ""}
                onClick={() => setDomain(value)}
              >
                {DOMAIN_LABEL[value]}
              </button>
            ))}
          </div>

          {options.length > 1 && (
            <div className="situation-chips" role="radiogroup" aria-label="Situation">
              {options.map((item) => (
                <button key={item.id} role="radio" aria-checked={choice === item.id}
                  className={choice === item.id ? "on" : ""}
                  onClick={() => setPicked({ ...picked, [domain]: item.id })}>
                  {item.title}
                </button>
              ))}
              <button role="radio" aria-checked={choice === RANDOM}
                className={choice === RANDOM ? "on" : ""}
                onClick={() => setPicked({ ...picked, [domain]: RANDOM })}>
                Surprise me
              </button>
            </div>
          )}

          <div className="brief" key={`${domain}-${choice}`}>
            {selected ? (
              <>
                <div className="brief-head">
                  <h2>{selected.title}</h2>
                  <p>{selected.summary}</p>
                </div>
                <div className="brief-block">
                  <span className="brief-label">Your part</span>
                  <p className="brief-role">{selected.caller_role}</p>
                </div>
                <div className="brief-block">
                  <span className="brief-label">Lines to try</span>
                  <ul className="brief-lines">
                    {selected.try_lines.map(({ hint, line }) => (
                      <li key={line}>
                        <span className="brief-line">“{line}”</span>
                        <span className="brief-hint">{hint}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </>
            ) : (
              <div className="brief-head">
                <h2>{choice === RANDOM ? "A situation picked at random" : "Loading the call"}</h2>
                <p>{choice === RANDOM ? "Your part appears on screen once the call starts." : ""}</p>
              </div>
            )}
          </div>

          <div className="lobby-action">
            <button className="start-call" onClick={start} disabled={status === "starting"}>
              {status === "starting" ? <SpinnerIcon size={20} /> : <MicIcon size={20} />}
              {status === "starting" ? "Connecting" : "Start call"}
            </button>
            {status === "mic" && <p className="lobby-note warn">Allow microphone access in the browser, then press Start call again.</p>}
            {status === "connect" && <p className="lobby-note warn">The agent could not be reached. Check that the server is running, then try again.</p>}
            {!status && <p className="lobby-note">Your voice is used only for this call and is not stored.</p>}
          </div>
        </section>
      </main>
    </div>
  );
}
