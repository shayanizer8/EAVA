import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api.js";
import { requestMicrophone } from "../lib/voice.js";
import { MicIcon, SpinnerIcon } from "../components/Icons.jsx";
import { DOMAIN_LABEL } from "../lib/format.js";

export default function StartCall() {
  const navigate = useNavigate();
  const [domain, setDomain] = useState("SuspiciousTransaction");
  const [status, setStatus] = useState(null); // null | "starting" | "mic" | "connect"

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
      const call = await api("/calls", { method: "POST", body: { domain, consent: true } });
      sessionStorage.setItem("eava_call", JSON.stringify({ ...call, domain, startedAt: Date.now() }));
      navigate("/call");
    } catch {
      setStatus("connect");
    }
  };

  return (
    <div className="call-screen">
      <header className="call-header"><span className="brand">Emotion-Aware Voice Agent</span></header>
      <main className="call-center">
        <div className="orb">
          <span className="ring r3" /><span className="ring r2" /><span className="sphere" />
        </div>
        <h1 className="call-title">Talk to the voice agent</h1>
        <p className="call-sub">Allow microphone access to begin.</p>

        <div className="segmented" role="radiogroup" aria-label="Call scenario">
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
