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

from services.agent.replies import ReplyWriter  # noqa: E402
from services.agent.script import SCRIPTS, TEMPLATES  # noqa: E402
from services.api import auth  # noqa: E402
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


@pytest.fixture()
def client(tmp_path, monkeypatch):
    config = yaml.safe_load(open("configs/app.yaml", encoding="utf-8"))
    config["storage"]["database"] = str(tmp_path / "eava.db")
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


def test_call_proceed_moves_to_next_scripted_question(client):
    call = client.post("/api/calls", json={"domain": "SuspiciousTransaction"}).json()
    script = SCRIPTS[Domain.SUSPICIOUS_TRANSACTION]
    assert call["agent_text"].endswith(script.questions[0])
    reply = turn(client, call["session_id"]).json()
    assert reply["action"] == "Proceed" and not reply["escalated"]
    assert reply["agent_text"].endswith(script.questions[1])
    # The policy saw the question the agent actually asked.
    assert client.fake.questions == [script.questions[0]]
    turn(client, call["session_id"])
    assert client.fake.questions[-1] == script.questions[1]


def test_clarify_keeps_topic_and_escalate_emits_handoff(client):
    call = client.post("/api/calls", json={"domain": "WelfareCheck"}).json()
    client.fake.next_action = "Clarify"
    clarify = turn(client, call["session_id"]).json()
    assert clarify["agent_text"] == TEMPLATES[Domain.WELFARE_CHECK][Action.CLARIFY]
    client.fake.next_action = "Escalate"
    escalate = turn(client, call["session_id"]).json()
    assert escalate["escalated"] and escalate["action"] == "Escalate"
    assert client.fake.questions[-1] == clarify["agent_text"]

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
    replies = [
        turn(client, call["session_id"]).json() for _ in SCRIPTS[Domain.WELFARE_CHECK].questions
    ]
    assert replies[-1]["done"] and replies[-1]["agent_text"].endswith(
        SCRIPTS[Domain.WELFARE_CHECK].closing
    )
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


def test_reply_writer_uses_templates_without_a_key_and_checks_action():
    writer = ReplyWriter(api_key="")
    reply = writer.write(Domain.WELFARE_CHECK, Action.ESCALATE, "Q?", "help")
    assert reply == type(reply)(TEMPLATES[Domain.WELFARE_CHECK][Action.ESCALATE], "template")
    assert ReplyWriter._plausible("Can you tell me more?", Action.CLARIFY)
    assert not ReplyWriter._plausible("Okay.", Action.CLARIFY)
    assert not ReplyWriter._plausible("Is that right?", Action.ESCALATE)
