const TOKEN_KEY = "eava_token";
const EMAIL_KEY = "eava_email";

function safeGet(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function safeSet(key, value) {
  try {
    if (value == null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* storage blocked: stay signed in for this page only */ }
}

let memoryToken = safeGet(TOKEN_KEY);

export const session = {
  token: () => memoryToken,
  email: () => safeGet(EMAIL_KEY),
  set(token, email) { memoryToken = token; safeSet(TOKEN_KEY, token); safeSet(EMAIL_KEY, email); },
  clear() { memoryToken = null; safeSet(TOKEN_KEY, null); safeSet(EMAIL_KEY, null); },
};

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export async function api(path, { method = "GET", body, form, raw } = {}) {
  const headers = {};
  if (memoryToken) headers.Authorization = `Bearer ${memoryToken}`;
  let payload;
  if (form) payload = form;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const response = await fetch(`/api${path}`, { method, headers, body: payload });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const data = await response.json(); message = data.detail || message; } catch { /* not JSON */ }
    if (response.status === 401 && path !== "/auth/login") {
      session.clear();
      const next = encodeURIComponent(window.location.pathname);
      window.location.assign(`/login?next=${next}`);
    }
    throw new ApiError(response.status, message);
  }
  if (raw) return response;
  return response.json();
}
