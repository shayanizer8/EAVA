import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { session } from "./lib/api.js";
import StartCall from "./pages/StartCall.jsx";
import ActiveCall from "./pages/ActiveCall.jsx";
import CallEnded from "./pages/CallEnded.jsx";
import Login from "./pages/Login.jsx";
import Demo from "./pages/Demo.jsx";
import Sessions from "./pages/Sessions.jsx";
import "@fontsource-variable/inter";
import "./styles.css";
import "./pages.css";

function RequireAuth({ children }) {
  const location = useLocation();
  if (!session.token()) {
    return <Navigate to={`/login?next=${encodeURIComponent(location.pathname)}`} replace />;
  }
  return children;
}

// No StrictMode: its double-run of effects would open the microphone and greet twice.
createRoot(document.getElementById("root")).render(
  <BrowserRouter>
    <Routes>
      <Route path="/" element={<StartCall />} />
      <Route path="/call" element={<ActiveCall />} />
      <Route path="/call/ended" element={<CallEnded />} />
      <Route path="/login" element={<Login />} />
      <Route path="/demo" element={<RequireAuth><Demo /></RequireAuth>} />
      <Route path="/sessions" element={<RequireAuth><Sessions /></RequireAuth>} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  </BrowserRouter>,
);
