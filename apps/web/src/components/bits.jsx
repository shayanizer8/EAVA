import { NavLink, useNavigate } from "react-router-dom";
import { useEffect, useRef, useState } from "react";
import { api, session } from "../lib/api.js";
import { TONES, capitalize, pct } from "../lib/format.js";
import { PauseIcon, PlayIcon, UserIcon } from "./Icons.jsx";

export function ActionPill({ action }) {
  if (!action) return <span className="pill">—</span>;
  return <span className={`pill ${action}`}>{action}</span>;
}

// The four mapped emotion scores as labelled bars; strong distress/fear turn red.
export function EmotionBars({ emotion, columns = 4 }) {
  if (!emotion) return <p className="muted small">Voice emotion unavailable (transcript-only fallback).</p>;
  return (
    <div className="emotion-grid" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {TONES.map((tone) => {
        const value = emotion[tone] ?? 0;
        const hot = (tone === "distress" || tone === "fear") && value >= 0.4;
        return (
          <div key={tone}>
            <div className="emotion-row">
              <span>{capitalize(tone)}</span>
              <span className={hot ? "hot-text" : ""}>{pct(value)}</span>
            </div>
            <div className={`bar ${hot ? "hot" : ""}`}><span style={{ width: pct(value) }} /></div>
          </div>
        );
      })}
    </div>
  );
}

const TONE_WORD = { distress: "Distressed", fear: "Fearful", calm: "Calm", sarcasm: "Sarcastic" };

// What the emotion model heard: the top tone in words, then all four scores as slim bars.
export function VoiceReading({ emotion }) {
  if (!emotion) {
    return <div className="reading"><span className="reading-top muted">Emotion unavailable</span></div>;
  }
  const sorted = TONES.map((t) => [t, emotion[t] ?? 0]).sort((a, b) => b[1] - a[1]);
  const [top, topValue] = sorted[0];
  const alarm = top === "fear" || top === "distress";
  return (
    <div className="reading">
      <div className="reading-top">
        <span className="muted">Sounds</span>
        <strong className={alarm ? "hot-text" : ""}>{TONE_WORD[top]}</strong>
        <span className="mono muted">{pct(topValue)}</span>
      </div>
      <div className="reading-bars">
        {sorted.map(([tone, value]) => (
          <div key={tone} className="reading-row" title={`${capitalize(tone)} ${pct(value)}`}>
            <span>{capitalize(tone)}</span>
            <div className={`bar ${(tone === "fear" || tone === "distress") && value >= 0.4 ? "hot" : ""}`}>
              <span style={{ width: pct(value) }} />
            </div>
            <span className="mono">{pct(value)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function TopBar() {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  return (
    <header className="topbar">
      <span className="brand">Emotion-Aware Voice Agent</span>
      <nav>
        <NavLink to="/demo">Demo and Results</NavLink>
        <NavLink to="/sessions">Session Records</NavLink>
        <NavLink to="/" end>Start a call</NavLink>
      </nav>
      <span className="spacer" />
      <div className="menu-wrap">
        <button className="icon-btn" aria-label="Account" onClick={() => setOpen(!open)}>
          <UserIcon />
        </button>
        {open && (
          <div className="menu card">
            <div className="muted small">{session.email()}</div>
            <button
              className="btn-ghost"
              onClick={() => { session.clear(); navigate("/login"); }}
            >
              Sign out
            </button>
          </div>
        )}
      </div>
    </header>
  );
}

// A play button with a static waveform drawn from the clip's own samples.
export function ClipPlayer({ clipId }) {
  const [peaks, setPeaks] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const audioRef = useRef(null);
  const urlRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    setPeaks(null); setPlaying(false); setProgress(0);
    (async () => {
      const response = await api(`/demo/audio/${clipId}`, { raw: true });
      const blob = await response.blob();
      if (cancelled) return;
      urlRef.current = URL.createObjectURL(blob);
      const audio = new Audio(urlRef.current);
      audio.ontimeupdate = () => setProgress(audio.duration ? audio.currentTime / audio.duration : 0);
      audio.onended = () => { setPlaying(false); setProgress(0); };
      audioRef.current = audio;
      try {
        const context = new OfflineAudioContext(1, 1, 16000);
        const buffer = await context.decodeAudioData(await blob.arrayBuffer());
        const data = buffer.getChannelData(0);
        const n = 56, size = Math.floor(data.length / n);
        const values = Array.from({ length: n }, (_, i) => {
          let max = 0;
          for (let j = i * size; j < (i + 1) * size; j++) max = Math.max(max, Math.abs(data[j]));
          return max;
        });
        const top = Math.max(...values, 0.01);
        if (!cancelled) setPeaks(values.map((v) => v / top));
      } catch { if (!cancelled) setPeaks([]); }
    })().catch(() => !cancelled && setPeaks([]));
    return () => {
      cancelled = true;
      if (audioRef.current) audioRef.current.pause();
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    };
  }, [clipId]);

  const toggle = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (playing) { audio.pause(); setPlaying(false); } else { audio.play(); setPlaying(true); }
  };

  return (
    <div className="clip-player inset">
      <button className="icon-btn" onClick={toggle} disabled={!peaks} aria-label={playing ? "Pause" : "Play"}>
        {playing ? <PauseIcon /> : <PlayIcon />}
      </button>
      <div className="clip-peaks">
        {(peaks || Array(56).fill(0.15)).map((v, i, all) => (
          <span
            key={i}
            style={{ height: `${10 + v * 90}%`, opacity: i / all.length <= progress ? 1 : 0.35 }}
          />
        ))}
      </div>
    </div>
  );
}
