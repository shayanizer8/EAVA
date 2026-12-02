"""Web API tests with a fake model pipeline (no models are loaded)."""

import importlib
import io
import json
import sys
import time

import numpy as np
import pytest
import soundfile as sf
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from services.agent.replies import (  # noqa: E402
    AgentWriter,
    Reply,
    Turn,
    build_prompt,
    last_question,
    valid,
)
from services.agent.script import CONTEXTS, TEMPLATES, situation  # noqa: E402
from services.api import auth  # noqa: E402
from services.api.pipeline import LocalPipeline  # noqa: E402
from shared.contracts import Action, Domain  # noqa: E402


class FakePipeline:
    name = "fake"

    def __init__(self) -> None:
        self.next_action = "Proceed"
        self.transcript = "Yes, that was me."
        self.questions: list[str] = []

    def start(self) -> None:
        pass

    def status(self) -> dict:
        return {"mode": "fake", "state": "ready"}

    def analyze(self, wav, domain, question, agents):
        self.questions.append(question)
        emotion = {"distress": 0.5, "fear": 0.3, "sarcasm": 0.05, "calm": 0.15}
        return {
            "transcript": self.transcript,
            "emotion": emotion,
            "top_tone": "Distress",
            "ser_confidence": 0.5,
            "degraded": False,
            "ser_error": None,
            "quality": None,
            "decisions": {
                agent: {
                    "action": self.next_action,
                    "probs": {"Proceed": 0.2, "Clarify": 0.3, "Escalate": 0.5},
                }
                for agent in agents
            },
            "latency_ms": {
                "asr": 100,
                "ser": 80,
                "perception": 101,
                "fusion": 0.1,
                "policy": {a: 20 for a in agents},
                "decision_total": 121,
            },
        }

    def speak(self, text):
        return None

    turn = LocalPipeline.turn  # the real whole-turn logic over the fake models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    config = yaml.safe_load(open("configs/app.yaml", encoding="utf-8"))
    config["storage"]["database"] = str(tmp_path / "eava.db")
    config["calls"].pop("situations_shown", None)  # tests see every situation by default
    config["demo"] = {
        "manifest": str(tmp_path / "none.csv"),
        "audio_results": str(tmp_path / "audio_eval"),
        "text_results": str(tmp_path / "comparison.json"),
    }
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("EAVA_APP_CONFIG", str(path))
    monkeypatch.setenv("EAVA_SECRET", "test-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    sys.modules.pop("services.api.app", None)
    module = importlib.import_module("services.api.app")
    fake = FakePipeline()
    monkeypatch.setattr(module, "PIPELINE", fake)
    module.DB.add_researcher("team@eava.test", auth.hash_password("correct horse"))
    with TestClient(module.app) as test_client:
        test_client.fake = fake
        yield test_client


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def login(client) -> dict:
    response = client.post(
        "/api/auth/login", json={"email": "Team@eava.test", "password": "correct horse"}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def turn(client, session_id):
    return client.post(
        f"/api/calls/{session_id}/turns", files={"audio": ("t.wav", wav_bytes(), "audio/wav")}
    )


def test_login_rejects_bad_password_and_protects_research_routes(client):
    bad = client.post("/api/auth/login", json={"email": "team@eava.test", "password": "nope"})
    assert bad.status_code == 401
    assert bad.json()["detail"] == "Incorrect email or password entered."
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/sessions", headers=login(client)).status_code == 200


def test_call_proceed_moves_to_next_goal(client):
    call = client.post("/api/calls", json={"domain": "SuspiciousTransaction"}).json()
    goals = situation(Domain.SUSPICIOUS_TRANSACTION).goals
    assert call["agent_text"].endswith(goals[0].example)  # fallback wording (no API key)
    reply = turn(client, call["session_id"]).json()
    assert reply["action"] == "Proceed" and not reply["escalated"] and not reply["done"]
    assert reply["agent_text"].endswith(goals[1].example)
    # The policy saw only the question the agent actually asked, not the greeting.
    assert client.fake.questions == [goals[0].example]
    turn(client, call["session_id"])
    assert client.fake.questions[-1] == goals[1].example


def test_clarify_keeps_topic_and_escalate_hands_off_and_ends(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.next_action = "Clarify"
    clarify = turn(client, call["session_id"]).json()
    assert clarify["agent_text"] == TEMPLATES[Domain.WELFARE_CHECK][Action.CLARIFY]
    assert not clarify["done"]
    client.fake.next_action = "Escalate"
    escalate = turn(client, call["session_id"]).json()
    assert escalate["escalated"] and escalate["action"] == "Escalate" and escalate["done"]
    assert client.fake.questions[-1] == clarify["agent_text"]
    assert client.post(f"/api/calls/{call['session_id']}/end").json()["escalated"]

    headers = login(client)
    detail = client.get(f"/api/sessions/{call['session_id']}", headers=headers).json()
    assert detail["final_action"] == "Escalate"
    assert detail["dominant_emotion"] == "Distress"
    assert [t["role"] for t in detail["turns"]] == ["agent", "caller", "agent", "caller", "agent"]
    assert len(detail["escalations"]) == 1 and detail["escalations"][0]["urgency"] == "High"
    caller = detail["turns"][1]
    assert caller["latency"]["decision_total"] == 121 and caller["audio_hash"]


def test_script_end_closes_and_end_call_records_duration(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    context = CONTEXTS[Domain.WELFARE_CHECK]
    replies = [turn(client, call["session_id"]).json() for _ in context.situations[0].goals]
    assert replies[-1]["done"] and replies[-1]["agent_text"] == context.closing
    time.sleep(0.01)
    ended = client.post(f"/api/calls/{call['session_id']}/end").json()
    assert ended["duration_s"] >= 0 and ended["code"].startswith("S-")
    assert turn(client, call["session_id"]).status_code == 404  # no turns after the call ends


def test_no_speech_is_ignored(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.transcript = "  "
    assert turn(client, call["session_id"]).json() == {"status": "no_speech"}
    headers = login(client)
    assert (
        client.get(f"/api/sessions/{call['session_id']}", headers=headers).json()["caller_turns"]
        == 0
    )


def test_session_filters_and_delete(client):
    headers = login(client)
    first = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    turn(client, first["session_id"])
    second = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.next_action = "Escalate"
    turn(client, second["session_id"])
    escalated = client.get("/api/sessions?action=Escalate", headers=headers).json()
    assert [s["id"] for s in escalated] == [second["session_id"]]
    assert (
        client.delete(f"/api/sessions/{second['session_id']}", headers=headers).status_code == 200
    )
    assert client.get(f"/api/sessions/{second['session_id']}", headers=headers).status_code == 404


def test_delete_several_sessions(client):
    headers = login(client)
    ids = [client.post("/api/calls", json={"domain": "WelfareCheck"}).json()["session_id"] for _ in range(3)]
    for session_id in ids:
        turn(client, session_id)
    body = {"ids": [ids[0], ids[1], ids[0], "unknown"]}
    assert client.post("/api/sessions/delete", json=body).status_code == 401
    response = client.post("/api/sessions/delete", json=body, headers=headers)
    assert response.status_code == 200 and response.json() == {"deleted": 2}
    remaining = [s["id"] for s in client.get("/api/sessions", headers=headers).json()]
    assert remaining == [ids[2]]
    assert client.post("/api/sessions/delete", json={"ids": []}, headers=headers).status_code == 422


def test_results_export(client, tmp_path):
    metrics = {
        "examples": 4,
        "accuracy": 0.75,
        "macro_f1": 0.7,
        "paired": {"rate": 0.5},
        "per_class": {a: {"recall": 0.5} for a in ("Proceed", "Clarify", "Escalate")},
    }
    (tmp_path / "comparison.json").write_text(
        json.dumps(
            {
                "emotion_aware": metrics,
                "baseline": metrics | {"accuracy": 0.5},
                "mcnemar_emotion_vs_baseline": {
                    "first_only_correct": 1,
                    "second_only_correct": 0,
                    "p_value": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    headers = login(client)
    tables = client.get("/api/results", headers=headers).json()
    accuracy = tables["text_test"]["rows"][0]
    assert (accuracy["baseline"], accuracy["emotion"]) == (0.5, 0.75)
    csv_text = client.get("/api/results/export?format=csv", headers=headers).text
    assert "text_test,accuracy,0.5000,0.7500" in csv_text


def test_tokens_expire_and_resist_tampering():
    secret = b"s"
    token = auth.issue_token("a@b.c", secret)
    assert auth.read_token(token, secret) == "a@b.c"
    assert auth.read_token(token, b"other") is None
    assert auth.read_token(auth.issue_token("a@b.c", secret, hours=-1), secret) is None
    assert auth.verify_password("pw123456", auth.hash_password("pw123456"))
    assert not auth.verify_password("wrong", auth.hash_password("pw123456"))


HISTORY = [
    Turn("agent", "Hello, this is Sara. Did you authorise the transfer?"),
    Turn("caller", "Yes, a man on the phone told me to."),
]
FEAR = {"distress": 0.2, "fear": 0.7, "sarcasm": 0.0, "calm": 0.1}


def test_writer_falls_back_to_templates_without_a_key():
    writer = AgentWriter(api_key="")
    reply = writer.reply(Domain.WELFARE_CHECK, Action.ESCALATE, HISTORY, FEAR)
    assert reply == Reply(TEMPLATES[Domain.WELFARE_CHECK][Action.ESCALATE], "template")


def test_prompt_carries_context_history_voice_and_fixed_decision():
    system, prompt = build_prompt(
        Domain.SUSPICIOUS_TRANSACTION,
        HISTORY,
        Action.CLARIFY,
        FEAR,
        "Ask one question.",
        situation(Domain.SUSPICIOUS_TRANSACTION),
    )
    assert "Sara" in system and "150,000" in system and "Never ask for a PIN" in system
    assert "You never decide" in system
    assert "Caller: Yes, a man on the phone told me to." in prompt
    assert "mostly fearful" in prompt and "Decision for this answer (final): CLARIFY" in prompt
    demo_system, _ = build_prompt(Domain.SUSPICIOUS_TRANSACTION, HISTORY, None, None, "x")
    assert "150,000" not in demo_system  # test-set clips have their own situation


@pytest.mark.parametrize(
    ("action", "llm_text", "expected_source"),
    [
        (Action.CLARIFY, "I hear you. Who exactly asked you to send it?", "llm"),
        (Action.CLARIFY, "Okay, noted.", "template"),  # Clarify must ask one question
        (Action.ESCALATE, "I'm passing this to a fraud specialist now. Please stay safe.", "llm"),
        (Action.ESCALATE, "Shall I transfer you?", "template"),  # Escalate must not ask
        (Action.CLARIFY, "Can you read me your PIN?", "template"),  # never ask for credentials
    ],
)
def test_llm_replies_are_validated_against_the_action(
    monkeypatch, action, llm_text, expected_source
):
    writer = AgentWriter(api_key="key")
    monkeypatch.setattr(writer, "_generate", lambda system, prompt: llm_text)
    reply = writer.reply(Domain.SUSPICIOUS_TRANSACTION, action, HISTORY, FEAR)
    assert reply.source == expected_source
    if expected_source == "llm":
        assert reply.text == llm_text


def test_proceed_asks_the_next_goal_and_failures_fall_back(monkeypatch):
    goals = situation(Domain.WELFARE_CHECK).goals
    writer = AgentWriter(api_key="key")

    def boom(system, prompt):
        raise TimeoutError("slow")

    monkeypatch.setattr(writer, "_generate", boom)
    reply = writer.reply(Domain.WELFARE_CHECK, Action.PROCEED, HISTORY, None, goals[0], goals[1])
    assert reply.source == "template" and reply.text.endswith(goals[1].example)
    assert writer.last_error.startswith("TimeoutError")


def test_last_question_is_what_the_policy_sees():
    assert (
        last_question("Hello, I'm Sara from your bank. Did you send it? Thanks.")
        == "Did you send it?"
    )
    assert last_question("No question here.") == "No question here."


def test_situations_are_listed_with_caller_cards(client):
    listed = client.get("/api/situations").json()  # caller side: no login needed
    for domain in Domain:
        options = listed[domain.value]
        assert len(options) == len(CONTEXTS[domain].situations) >= 3
        assert len({o["id"] for o in options}) == len(options)
        assert all(o["caller_role"] and o["try_lines"] for o in options)


def test_call_follows_the_chosen_situation(client):
    chosen = situation(Domain.WELFARE_CHECK, "missed-medicine")
    call = client.post(
        "/api/calls", json={"domain": "WelfareCheck", "situation": "missed-medicine"}
    ).json()
    assert call["situation"]["id"] == "missed-medicine"
    assert call["agent_text"].endswith(chosen.goals[0].example)
    reply = turn(client, call["session_id"]).json()
    assert reply["agent_text"].endswith(chosen.goals[1].example)
    headers = login(client)
    detail = client.get(f"/api/sessions/{call['session_id']}", headers=headers).json()
    assert detail["situation"] == chosen.title


def test_random_and_unknown_situations(client):
    ids = {o.id for o in CONTEXTS[Domain.SUSPICIOUS_TRANSACTION].situations}
    call = client.post(
        "/api/calls", json={"domain": "SuspiciousTransaction", "situation": "random"}
    ).json()
    assert call["situation"]["id"] in ids
    bad = client.post("/api/calls", json={"domain": "WelfareCheck", "situation": "nope"})
    assert bad.status_code == 422


def test_turn_returns_both_agents_decisions_for_the_evidence_panel(client):
    call = client.post("/api/calls", json={"domain": "SuspiciousTransaction"}).json()
    reply = turn(client, call["session_id"]).json()
    assert set(reply["decisions"]) == {"emotion", "baseline"}
    assert reply["decisions"]["emotion"]["probs"]["Escalate"] == 0.5
    assert reply["policy_action"] == reply["action"] == "Proceed"
    assert reply["guardrail"] is None and reply["top_tone"] == "Distress"


def test_repeated_clarify_is_handed_to_a_person(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.next_action = "Clarify"
    first, second = turn(client, call["session_id"]).json(), turn(client, call["session_id"]).json()
    assert first["action"] == second["action"] == "Clarify" and not second["done"]
    third = turn(client, call["session_id"]).json()
    assert third["policy_action"] == "Clarify" and third["action"] == "Escalate"
    assert third["guardrail"] == "clarify_limit" and third["done"] and third["escalated"]
    headers = login(client)
    detail = client.get(f"/api/sessions/{call['session_id']}", headers=headers).json()
    caller = [t for t in detail["turns"] if t["role"] == "caller"][-1]
    assert caller["decision"]["guardrail"] == "clarify_limit"
    assert caller["decision"]["agents"]["emotion"]["action"] == "Clarify"  # policy kept as is
    assert detail["escalations"][0]["reason"].startswith("Guardrail")


def test_proceed_resets_the_clarify_count(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    for action in ("Clarify", "Clarify", "Proceed", "Clarify", "Clarify"):
        client.fake.next_action = action
        reply = turn(client, call["session_id"]).json()
        assert reply["action"] == action and reply["guardrail"] is None


def test_old_database_files_gain_the_new_columns(tmp_path):
    import sqlite3

    from services.api.db import Database

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, number INTEGER UNIQUE NOT NULL, "
            "domain TEXT NOT NULL, session_type TEXT NOT NULL, started_at TEXT NOT NULL, "
            "ended_at TEXT, status TEXT NOT NULL, consent INTEGER NOT NULL, "
            "config_version TEXT NOT NULL, pipeline TEXT NOT NULL, step INTEGER NOT NULL "
            "DEFAULT 0, last_question TEXT NOT NULL, escalated INTEGER NOT NULL DEFAULT 0)"
        )
        db.execute(
            "INSERT INTO sessions (id, number, domain, session_type, started_at, status, "
            "consent, config_version, pipeline, last_question) "
            "VALUES ('a', 1, 'WelfareCheck', 'Call', '2026-11-01T00:00:00+00:00', "
            "'Completed', 1, 'x', 'local', 'q')"
        )
    old = Database(path).session("a")
    assert old["situation"] is None and old["clarify_count"] == 0


@pytest.mark.parametrize(
    ("text", "allowed"),
    [
        ("I understand, and you are completely safe. Who asked you to pay?", False),
        ("Please do not worry, you are in safe hands. I'm passing this to a specialist.", False),
        ("Your account is secure now, and a specialist will call you.", False),
        ("Everything will be fine. A colleague will follow up today.", False),
        ("You'll be okay. Someone from our team will visit you today.", False),
        ("I'm holding this payment and passing your case to a fraud specialist.", True),
        ("Do you feel safe at home?", True),  # asking about safety is fine
        ("Is someone there who keeps you safe overnight?", True),
    ],
)
def test_replies_never_promise_safety_or_outcomes(text, allowed):
    assert valid(text, text.endswith("?")) is allowed


def test_fallback_wording_obeys_the_same_rules():
    for domain, context in CONTEXTS.items():
        assert valid(context.closing, False) and valid(context.greeting, False)
        for action, text in TEMPLATES[domain].items():
            assert valid(text, action == Action.CLARIFY), text


# Whole turn in one request (remote GPU worker) -------------------------------------------


def test_gpu_worker_turn_endpoint_decides_words_and_speaks():
    import base64

    from services.agent.turn import TurnPlan  # noqa: F401 - plan shape is checked below
    from services.gpu.server import create_app

    class FakeEngine:
        def __init__(self):
            self.fake = FakePipeline()
            self.spoken = []

        def analyze(self, audio, domain, question, agents):
            assert audio.dtype.name == "float32" and len(audio) == 16000
            return self.fake.analyze(b"", domain, question, agents)

        def speak(self, text):
            self.spoken.append(text)
            return b"ID3fake-mp3"

        def info(self):
            return {}

    engine = FakeEngine()
    worker = TestClient(create_app(engine, "tok", AgentWriter(api_key="")))
    body = {
        "audio_b64": base64.b64encode(wav_bytes()).decode(),
        "domain": "WelfareCheck",
        "agent_question": "How have you been feeling this week?",
        "agents": ["emotion", "baseline"],
        "situation": "after-discharge",
        "step": 0,
        "history": [{"role": "agent", "text": "How have you been feeling this week?"}],
    }
    assert worker.post("/turn", json=body).status_code == 401
    reply = worker.post("/turn", json=body, headers={"Authorization": "Bearer tok"}).json()
    goals = situation(Domain.WELFARE_CHECK, "after-discharge").goals
    assert reply["plan"]["action"] == "Proceed" and reply["plan"]["step"] == 1
    assert reply["plan"]["text"].endswith(goals[1].example)
    assert engine.spoken == [reply["plan"]["text"]]
    assert reply["audio_mime"] == "audio/mpeg"
    engine.fake.transcript = " "
    silent = worker.post("/turn", json=body, headers={"Authorization": "Bearer tok"}).json()
    assert silent["plan"] is None and silent["audio_b64"] is None


def test_remote_turn_uploads_compact_audio_and_falls_back_locally(monkeypatch):
    import base64

    from services.agent.turn import CallState
    from services.api.pipeline import RemotePipeline

    fake = FakePipeline()
    remote = RemotePipeline("http://worker", "tok", fake)
    state = CallState(situation(Domain.WELFARE_CHECK), 0, 0, 2, ())
    sent = {}

    def worker(path, body=None):
        sent.update(body)
        info = sf.info(io.BytesIO(base64.b64decode(body["audio_b64"])))
        assert info.format == "FLAC" and info.samplerate == 16000
        analysis = fake.analyze(b"", Domain.WELFARE_CHECK, "q", ("emotion",))
        plan = {"action": "Proceed", "text": "Next?", "step": 1}
        return {"analysis": analysis, "plan": plan, "audio_b64": None}

    monkeypatch.setattr(remote, "_call", worker)
    outcome = remote.turn(wav_bytes(), Domain.WELFARE_CHECK, "q", ("emotion",), state, None)
    assert outcome["analysis"]["served_by"] == "remote" and outcome["plan"]["step"] == 1
    assert sent["situation"] == "weekly-check-in" and sent["max_clarify"] == 2

    def down(path, body=None):
        raise OSError("worker down")

    monkeypatch.setattr(remote, "_call", down)
    writer = AgentWriter(api_key="")
    outcome = remote.turn(wav_bytes(), Domain.WELFARE_CHECK, "q", ("emotion",), state, writer)
    assert outcome["analysis"]["served_by"] == "local-fallback"
    assert outcome["plan"]["action"] == "Proceed"


def test_llm_has_a_hard_deadline(monkeypatch):
    writer = AgentWriter(api_key="key", timeout_s=0.2)

    def slow(system, prompt):
        time.sleep(1.5)
        return "Too late. What next?"

    monkeypatch.setattr(writer, "_generate", slow)
    start = time.perf_counter()
    reply = writer.reply(Domain.WELFARE_CHECK, Action.CLARIFY, HISTORY, FEAR)
    assert time.perf_counter() - start < 1.0
    assert reply.source == "template" and writer.last_error.startswith("TimeoutError")


def test_speech_is_compressed_and_labelled():
    from services.agent.speech import audio_mime, encode_speech

    tone = (np.sin(np.linspace(0, 2000, 24000 * 3)) * 0.2).astype(np.float32)
    mp3 = encode_speech(tone)
    buffer = io.BytesIO()
    sf.write(buffer, tone, 24000, format="WAV", subtype="PCM_16")
    assert len(mp3) < len(buffer.getvalue()) / 4
    assert audio_mime(mp3) == "audio/mpeg" and audio_mime(buffer.getvalue()) == "audio/wav"
    assert audio_mime(None) is None


def test_upload_audio_is_lossless_16k_flac():
    from services.perception.audio import compact_for_upload, load_audio

    signal = (np.random.default_rng(0).standard_normal(48000) * 0.1).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, signal, 16000, format="WAV", subtype="PCM_16")
    wav = buffer.getvalue()
    flac = compact_for_upload(wav)
    assert sf.info(io.BytesIO(flac)).format == "FLAC"
    assert np.array_equal(load_audio(io.BytesIO(flac)), load_audio(io.BytesIO(wav)))


def test_llm_request_asks_for_minimal_thinking(monkeypatch):
    import urllib.request

    sent = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "Who asked you to pay?"}]}}]}
            ).encode()

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    reply = AgentWriter(api_key="key").reply(
        Domain.SUSPICIOUS_TRANSACTION, Action.CLARIFY, HISTORY, FEAR
    )
    assert reply == Reply("Who asked you to pay?", "llm")
    assert sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    AgentWriter(api_key="key", thinking_level=None).reply(
        Domain.SUSPICIOUS_TRANSACTION, Action.CLARIFY, HISTORY, FEAR
    )
    assert "thinkingConfig" not in sent["generationConfig"]


def test_worker_connection_is_kept_open_and_reopened(monkeypatch):
    import http.server
    import threading

    from services.api.pipeline import KeepAlive

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive

        def do_GET(self):
            seen.append(self.client_address[1])  # client port: same port = same connection
            status = 503 if self.path.endswith("/down") else 200
            body = b'{"ok": true}'
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = KeepAlive(f"http://127.0.0.1:{server.server_port}/base", 5)
        assert conn.request("GET", "/a", None, {}) == b'{"ok": true}'
        conn.request("GET", "/b", None, {})
        assert seen[0] == seen[1]  # one connection for both requests
        conn._conn.sock.close()  # the worker side dropped the connection
        assert conn.request("GET", "/c", None, {}) == b'{"ok": true}'  # reopened and retried
        with pytest.raises(OSError, match="HTTP 503"):
            conn.request("GET", "/down", None, {})
    finally:
        server.shutdown()


def test_results_say_where_the_recorded_audio_run_happened(client, tmp_path):
    audio = tmp_path / "audio_eval"
    audio.mkdir()
    metrics = {
        "examples": 4,
        "accuracy": 0.75,
        "macro_f1": 0.7,
        "paired": {"rate": 0.5},
        "per_class": {a: {"recall": 0.5} for a in ("Proceed", "Clarify", "Escalate")},
    }
    (audio / "summary.json").write_text(
        json.dumps(
            {
                "clips": 4,
                "device": "Laptop CPU",
                "models": {"asr": "small.en"},
                "emotion_aware": metrics,
                "baseline": metrics,
                "mcnemar_emotion_vs_baseline": {"p_value": 1.0},
            }
        ),
        encoding="utf-8",
    )
    table = client.get("/api/results", headers=login(client)).json()["real_audio"]
    assert table["recorded"] == {"device": "Laptop CPU", "asr": "small.en"}
    assert table["examples"] == 4


def test_start_screen_offers_only_the_configured_situations(client, monkeypatch):
    import services.api.app as module

    shown = {"SuspiciousTransaction": ["bank-impersonation"], "WelfareCheck": ["weekly-check-in"]}
    monkeypatch.setitem(module.CONFIG["calls"], "situations_shown", shown)
    listed = client.get("/api/situations").json()
    assert {d: [o["id"] for o in v] for d, v in listed.items()} == shown
    call = client.post("/api/calls", json={"domain": "SuspiciousTransaction"}).json()
    assert call["situation"]["id"] == "bank-impersonation"  # default is the shown one
    random_call = client.post(
        "/api/calls", json={"domain": "WelfareCheck", "situation": "random"}
    ).json()
    assert random_call["situation"]["id"] == "weekly-check-in"
    # Hidden situations stay in the code and can still be started by id.
    hidden = client.post(
        "/api/calls", json={"domain": "WelfareCheck", "situation": "after-discharge"}
    ).json()
    assert hidden["situation"]["id"] == "after-discharge"


def test_a_call_that_finishes_is_closed_by_the_server(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.next_action = "Escalate"
    assert turn(client, call["session_id"]).json()["done"]
    detail = client.get(f"/api/sessions/{call['session_id']}", headers=login(client)).json()
    assert detail["status"] == "Completed"  # even if the browser never reports the end
    assert client.post(f"/api/calls/{call['session_id']}/end").json()["escalated"]
