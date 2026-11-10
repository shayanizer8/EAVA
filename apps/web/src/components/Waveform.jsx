import { useEffect, useRef } from "react";

const BARS = 41;
// Diamond envelope: tall in the middle, short at the edges.
const ENVELOPE = Array.from({ length: BARS }, (_, i) => 1 - Math.abs(i - (BARS - 1) / 2) / ((BARS - 1) / 2));

// Animated bar waveform driven by a live level (0..~0.3 RMS) read from levelRef.
export default function Waveform({ levelRef, mode = "listening", height = 260 }) {
  const barsRef = useRef([]);
  const smooth = useRef(0);

  useEffect(() => {
    let frame;
    const tick = (time) => {
      const raw = levelRef.current || 0;
      smooth.current = smooth.current * 0.8 + Math.min(raw * 9, 1) * 0.2;
      const t = time / 1000;
      barsRef.current.forEach((bar, i) => {
        if (!bar) return;
        const env = 0.12 + 0.88 * ENVELOPE[i];
        let amp;
        if (mode === "thinking") amp = 0.18 + 0.12 * Math.sin(t * 3 + i * 0.35);
        else if (mode === "idle") amp = 0.08;
        else amp = 0.1 + smooth.current * (0.6 + 0.4 * Math.abs(Math.sin(t * 7 + i * 1.7)));
        bar.style.transform = `scaleY(${Math.max(0.04, env * amp * 1.6)})`;
      });
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [levelRef, mode]);

  return (
    <div className="waveform" style={{ height }} aria-hidden="true">
      {ENVELOPE.map((env, i) => (
        <span
          key={i}
          ref={(el) => (barsRef.current[i] = el)}
          style={{ opacity: 0.3 + 0.7 * env, height }}
        />
      ))}
    </div>
  );
}
