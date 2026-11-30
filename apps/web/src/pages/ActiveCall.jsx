import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api.js";
import { VoiceCapture, playReply, stopReply } from "../lib/voice.js";
import Waveform from "../components/Waveform.jsx";
import { MicIcon } from "../components/Icons.jsx";
import { CallerCard, EvidencePanel } from "../components/CallPanels.jsx";
import { clock } from "../lib/format.js";

const EVIDENCE_KEY = "eava_show_evidence";
function evidenceDefault() {
  try { return localStorage.getItem(EVIDENCE_KEY) !== "off"; } catch { return true; }
}

const STEPS = [
  ["listening", "Listening"],
  ["speaking", "Agent speaking"],
  ["escalated", "Escalated"],
];

export default function ActiveCall() {
  const navigate = useNavigate();
  const [call] = useState(() => JSON.parse(sessionStorage.getItem("eava_call") || "null"));
  const [phase, setPhase] = useState("connecting"); // connecting | speaking | listening | thinking
  const [escalated, setEscalated] = useState(false);
  const [muted, setMuted] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [agentLine, setAgentLine] = useState("");
  const [callerLine, setCallerLine] = useState("");
  const [error, setError] = useState("");
  const [turns, setTurns] = useState([]); // evidence for each caller turn
  const [showEvidence, setShowEvidence] = useState(evidenceDefault);
  const levelRef = useRef(0);
  const captureRef = useRef(null);
  const endedRef = useRef(false);
  const mutedRef = useRef(false);

  const endCall = useCallback(async () => {
    if (endedRef.current) return;
    endedRef.current = true;
    stopReply();
    captureRef.current?.stop();
    let summary = { duration_s: (Date.now() - call.startedAt) / 1000, code: call.code };
    try { summary = await api(`/calls/${call.session_id}/end`, { method: "POST" }); } catch { /* show local duration */ }
    sessionStorage.removeItem("eava_call");
    navigate("/call/ended", { replace: true, state: { ...summary, situation: call.situation } });
  }, [call, navigate]);

  const listen = useCallback(() => {
    if (endedRef.current) return;
    setPhase("listening");
    if (!mutedRef.current) captureRef.current?.resume();
  }, []);

  const speak = useCallback(async (text, audio, mime, done) => {
    captureRef.current?.pause();
    setPhase("speaking");
    setAgentLine(text);
    await playReply(text, audio, (level) => (levelRef.current = level), mime);
    if (done) endCall();
    else listen();
  }, [endCall, listen]);

  const onUtterance = useCallback(async (wav) => {
    setPhase("thinking");
    setError("");
    const form = new FormData();
    form.append("audio", wav, "turn.wav");
    try {
      const turn = await api(`/calls/${call.session_id}/turns`, { method: "POST", form });
      if (turn.status === "no_speech") { listen(); return; }
      setCallerLine(turn.transcript);
      setTurns((previous) => [...previous, {
        transcript: turn.transcript,
        emotion: turn.emotion,
        degraded: turn.degraded,
        decisions: turn.decisions || { emotion: { action: turn.action } },
        guardrail: turn.guardrail,
        latency: turn.latency_ms,
      }]);
      if (turn.escalated) setEscalated(true);
      await speak(turn.agent_text, turn.agent_audio_b64, turn.agent_audio_mime, turn.done);
    } catch (err) {
      setError(err.message || "Something went wrong. Please speak again.");
      listen();
    }
  }, [call, listen, speak]);

  useEffect(() => {
    if (!call) { navigate("/", { replace: true }); return undefined; }
    const capture = new VoiceCapture({
      onUtterance,
      onLevel: (level) => { if (captureRef.current && !captureRef.current.paused) levelRef.current = level; },
    });
    captureRef.current = capture;
    capture.start()
      .then(() => speak(call.agent_text, call.agent_audio_b64, call.agent_audio_mime, false))
      .catch(() => setError("Microphone access is required to start a session."));
    const timer = setInterval(() => setElapsed((Date.now() - call.startedAt) / 1000), 500);
    return () => { clearInterval(timer); stopReply(); capture.stop(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggleMute = () => {
    const next = !muted;
    setMuted(next);
    mutedRef.current = next;
    if (next) captureRef.current?.pause();
    else if (phase === "listening") captureRef.current?.resume();
  };

  const toggleEvidence = () => {
    const next = !showEvidence;
    setShowEvidence(next);
    try { localStorage.setItem(EVIDENCE_KEY, next ? "on" : "off"); } catch { /* not remembered */ }
  };

  if (!call) return null;
  const active = escalated ? "escalated" : phase === "speaking" ? "speaking" : "listening";
  const caption = {
    connecting: "Connecting",
    speaking: "Agent speaking",
    listening: muted ? "Muted" : "Listening",
    thinking: "Thinking",
  }[phase];

  return (
    <div className={`call-screen in-call ${showEvidence ? "with-aside" : ""}`}>
      <header className="call-header compact">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <div className="stepper">
          {STEPS.map(([key, label], i) => (
            <span key={key} className={active === key ? "on" : ""}>{i + 1}. {label}</span>
          ))}
        </div>
        <div className="header-right">
          <button
            className={`evidence-toggle ${showEvidence ? "on" : ""}`}
            onClick={toggleEvidence}
            aria-pressed={showEvidence}
          >
            {showEvidence ? "Hide" : "Show"} decisions
          </button>
          <span className="timer mono"><span className="rec-dot" />{clock(elapsed)}</span>
        </div>
      </header>
      <div className="call-body">
        <main className="call-stage">
          <div className="stage-center">
            <Waveform levelRef={levelRef} mode={phase === "thinking" ? "thinking" : muted ? "idle" : "listening"} />
            <div className="wave-caption">{caption}</div>
            <div className="captions">
              {agentLine && <p><span className="who">Agent</span>{agentLine}</p>}
              {callerLine && <p className="you"><span className="who">You</span>{callerLine}</p>}
              {error && <p className="error-line">{error}</p>}
            </div>
          </div>
          <div className="call-controls">
            <button className={`round-btn ${muted ? "muted" : ""}`} onClick={toggleMute} aria-label={muted ? "Unmute" : "Mute"}>
              <MicIcon size={22} off={muted} />
            </button>
            <button className="btn-primary end-btn" onClick={endCall}><span className="rec-dot" />End call</button>
          </div>
          <CallerCard situation={call.situation} strip />
        </main>
        {showEvidence && (
          <aside className="call-aside">
            <EvidencePanel turns={turns} thinking={phase === "thinking"} />
          </aside>
        )}
      </div>
    </div>
  );
}
