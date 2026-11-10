# Web app

`apps/web` is one React (Vite) app with two parts:

| Screen | Route | Who |
|---|---|---|
| Start call, active call, call ended | `/`, `/call`, `/call/ended` | Caller (no login) |
| Team sign in | `/login` | Researcher |
| Demo and Results | `/demo` | Researcher |
| Session Records | `/sessions` | Researcher |

The browser records the microphone, detects the end of each sentence (energy-based voice
activity detection), and uploads it to the API (`services/api`). The reply comes back as
text plus Kokoro TTS audio; if the server has no TTS, the browser speaks it.

```powershell
cd apps\web
npm install
npm run build      # the API then serves the app at http://127.0.0.1:8000
npm run dev        # or: live-reload dev server on :5173 (API must run on :8000)
```
