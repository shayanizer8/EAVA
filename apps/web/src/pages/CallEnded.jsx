import { useLocation, useNavigate } from "react-router-dom";
import { PhoneIcon } from "../components/Icons.jsx";
import { clock } from "../lib/format.js";
import { TeamLink } from "../components/CallPanels.jsx";

export default function CallEnded() {
  const navigate = useNavigate();
  const { state } = useLocation();
  const duration = state?.duration_s ?? 0;
  return (
    <div className="call-screen">
      <header className="call-header">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <TeamLink />
      </header>
      <main className="call-center">
        <div className="orb ended">
          <span className="ring r3" /><span className="ring r2" /><span className="core"><span /></span>
        </div>
        <h1 className="call-title">Call ended</h1>
        <p className="call-sub">
          {state?.escalated
            ? "Your call has been passed to a human reviewer, who will follow up with you."
            : "Thanks for talking with us."}
        </p>
        <div className="duration-row">
          <span><span className="dot" />Duration</span>
          <span className="mono">{clock(duration)}</span>
        </div>
        <button className="btn-primary wide" onClick={() => navigate("/")}>
          <PhoneIcon /> Start a new call
        </button>
      </main>
    </div>
  );
}
