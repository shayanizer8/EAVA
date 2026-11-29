import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api.js";
import { requestMicrophone } from "../lib/voice.js";
import { MicIcon, SpinnerIcon } from "../components/Icons.jsx";
import { CallerCard, TeamLink } from "../components/CallPanels.jsx";
import { DOMAIN_LABEL } from "../lib/format.js";

const RANDOM = "random";

export default function StartCall() {
  const navigate = useNavigate();
  const [domain, setDomain] = useState("SuspiciousTransaction");
  const [situations, setSituations] = useState(null); // { domain: [situation, ...] }
  const [picked, setPicked] = useState({}); // domain -> situation id or "random"
  const [status, setStatus] = useState(null); // null | "starting" | "mic" | "connect"

  useEffect(() => {
    api("/situations").then(setSituations).catch(() => setSituations({}));
  }, []);

  const options = situations?.[domain] || [];
  const choice = picked[domain] ?? options[0]?.id ?? null;
  const selected = options.find((s) => s.id === choice);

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
    <div className="call-screen">
      <header className="call-header">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <TeamLink />
      </header>
      <main className="call-center start">
        <div className="orb small">
          <span className="ring r3" /><span className="ring r2" /><span className="sphere" />
        </div>
        <h1 className="call-title">Talk to the voice agent</h1>
        <p className="call-sub">Choose a call, read your role, then allow microphone access.</p>

        <div className="segmented" role="radiogroup" aria-label="Call domain">
          {Object.entries(DOMAIN_LABEL).map(([value, label]) => (
            <button
              key={value}
              role="radio"
              aria-checked={domain === value}
              className={domain === value ? "on" : ""}
              onClick={() => setDomain(value)}
            >
              {label}
            </button>
          ))}
        </div>

        {options.length > 0 && (
          <div className={`situation-list ${options.length === 1 ? "single" : ""}`} role="radiogroup" aria-label="Call situation">
            {options.map((item) => (
              <button
                key={item.id}
                role="radio"
                aria-checked={choice === item.id}
                className={`situation ${choice === item.id ? "on" : ""}`}
                onClick={() => setPicked({ ...picked, [domain]: item.id })}
              >
                <strong>{item.title}</strong>
                <span>{item.summary}</span>
              </button>
            ))}
            {options.length > 1 && <button
              role="radio"
              aria-checked={choice === RANDOM}
              className={`situation ${choice === RANDOM ? "on" : ""}`}
              onClick={() => setPicked({ ...picked, [domain]: RANDOM })}
            >
              <strong>Surprise me</strong>
              <span>A random situation; your role appears when the call starts.</span>
            </button>}
          </div>
        )}

        {selected && <CallerCard situation={selected} />}

        <button className="btn-primary start-btn" onClick={start} disabled={status === "starting"}>
          {status === "starting" ? <SpinnerIcon size={20} /> : <MicIcon size={20} />}
          Start Call
        </button>
        <p className="fine">Your voice is used only for this session.</p>

        {status === "mic" && (
          <div className="notice"><span className="dot" />Microphone access is required to start a session.</div>
        )}
        {status === "connect" && (
          <div className="notice"><span className="dot red" />Unable to connect. Please try again.</div>
        )}
      </main>
    </div>
  );
}
