// The agent the caller is about to speak with (or just spoke with): a matte black card with
// the agent's name and a voice signature that breathes while waiting and lies flat after.
const BARS = 29;
const SHAPE = Array.from({ length: BARS }, (_, i) => {
  const x = (i - (BARS - 1) / 2) / ((BARS - 1) / 2); // -1..1
  return 0.18 + 0.82 * Math.exp(-3.2 * x * x) * (0.75 + 0.25 * Math.cos(i * 1.9));
});

export default function AgentCard({ agent, state = "idle", note }) {
  return (
    <section className={`agent-card matte ${state}`} aria-label={agent ? `${agent.name}, ${agent.role}` : "Voice agent"}>
      <div className="agent-voice" aria-hidden="true">
        {SHAPE.map((h, i) => (
          <span key={i} style={{ "--h": h, "--d": `${(i % 7) * 0.11}s` }} />
        ))}
      </div>
      <div className="agent-id">
        <div>
          <div className="agent-name">{agent?.name || "Voice agent"}</div>
          <div className="agent-role">{agent?.role || "Emotion-aware voice agent"}</div>
        </div>
        {note && <div className="agent-note">{note}</div>}
      </div>
    </section>
  );
}
