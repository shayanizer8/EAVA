import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, session } from "../lib/api.js";
import { ArrowIcon, SpinnerIcon } from "../components/Icons.jsx";

export default function Login() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const result = await api("/auth/login", { method: "POST", body: { email, password } });
      session.set(result.token, result.email);
      navigate(params.get("next") || "/demo", { replace: true });
    } catch (err) {
      setError(err.status === 401 ? "Incorrect email or password entered." : err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login">
      <aside className="login-art">
        <span className="brand">Emotion-Aware Voice Agent</span>
        <p className="login-tagline">Hearing the words and the tone.</p>
      </aside>
      <main className="login-form-wrap">
        <form className="login-form" onSubmit={submit}>
          <h1>Team sign in</h1>
          <label className="label" htmlFor="email">Email</label>
          <input id="email" className="input-line" type="email" autoComplete="username"
            value={email} onChange={(e) => setEmail(e.target.value)} required />
          <label className="label" htmlFor="password">Password</label>
          <input id="password" className="input-line" type="password" autoComplete="current-password"
            value={password} onChange={(e) => setPassword(e.target.value)} required />
          {error && <p className="error-line">{error}</p>}
          <button className="btn-primary wide" type="submit" disabled={busy}>
            {busy ? <SpinnerIcon /> : null} Sign in <ArrowIcon />
          </button>
        </form>
      </main>
    </div>
  );
}
