"""End-to-end API tests on real PostgreSQL + pgvector, with the offline hash embedder and a scripted LLM.

    docker compose up -d pgvector
    docker compose exec pgvector psql -U rag -d rag -c "CREATE DATABASE rag_test"
    TEST_DATABASE_URL=postgresql+asyncpg://rag:<password>@localhost:5432/rag_test pytest
The test database is wiped. Never point it at real data.
"""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import SAMPLES
from tests.fakes import ScriptedLLM

FILES = ["leave_policy.md", "return_policy_ar.md", "it_security_policy.pdf", "shipping_faq_ar.txt"]


class FakeSender:
    def __init__(self):
        self.sent = []

    async def send_text(self, to, body):
        self.sent.append((to, body))
        return {}


@pytest.fixture(scope="module")
def settings(test_db_url, tmp_path_factory):
    return Settings(database_url=test_db_url, embedding_backend="hash", embedding_dim=384, generation_backend="none",
                    files_dir=str(tmp_path_factory.mktemp("files")), pgvector_index_threshold=5, file_max_size_mb=1,
                    whatsapp_verify_token="verify-me", whatsapp_app_secret="app-secret", whatsapp_project_id=1)


@pytest.fixture(scope="module")
def llm():
    return ScriptedLLM()


@pytest.fixture(scope="module")
def client(settings, llm):
    app = create_app(settings, generation=llm)
    with TestClient(app) as c:
        app.state.whatsapp_sender = FakeSender()
        yield c


def _upload(client, project_id, names):
    files = [("files", (n, (SAMPLES / n).read_bytes())) for n in names]
    return client.post(f"/api/v1/data/upload/{project_id}", files=files).json()


def test_health(client):
    h = client.get("/api/v1/health").json()
    assert h["database"] and h["vector_db"] == "pgvector" and h["generation"] == "fake:fake-model"


def test_projects_crud(client):
    p = client.post("/api/v1/projects", json={"name": "HR docs", "description": "policies"})
    assert p.status_code == 201
    assert client.post("/api/v1/projects", json={"name": "HR docs"}).status_code == 409
    assert any(x["name"] == "HR docs" for x in client.get("/api/v1/projects").json())


def test_upload_validation_and_dedupe(client):
    res = _upload(client, 1, FILES)
    assert [r["signal"] for r in res] == ["file_uploaded"] * 4
    assert _upload(client, 1, FILES[:1])[0]["signal"] == "file_duplicate"
    bad = client.post("/api/v1/data/upload/1", files=[("files", ("x.exe", b"MZ"))]).json()[0]
    assert bad["signal"] == "file_type_not_supported"
    big = client.post("/api/v1/data/upload/1", files=[("files", ("big.txt", b"a" * (1024 * 1024 + 1)))]).json()[0]
    assert big["signal"] == "file_size_exceeded"
    empty = client.post("/api/v1/data/upload/1", files=[("files", ("e.txt", b""))]).json()[0]
    assert empty["signal"] == "file_empty"
    assert len(client.get("/api/v1/data/files/1").json()) == 4


def test_process_then_push(client):
    bad = client.post("/api/v1/data/process/1", json={"chunk_size": 200, "overlap_size": 200})
    assert bad.status_code == 400
    job = client.post("/api/v1/data/process/1", json={"chunk_size": 300, "overlap_size": 50}).json()
    assert job["status"] == "SUCCESS" and job["result"]["processed_files"] == 4
    again = client.post("/api/v1/data/process/1", json={}).json()
    assert again["result"]["skipped_files"] == 4 and again["result"]["inserted_chunks"] == 0

    push = client.post("/api/v1/nlp/index/push/1", json={}).json()
    assert push["result"]["inserted_vectors"] == job["result"]["inserted_chunks"]
    info = client.get("/api/v1/nlp/index/info/1").json()
    assert info["vectors"] == push["result"]["inserted_vectors"] and info["hnsw_index"] is True
    assert all(f["status"] == "indexed" for f in client.get("/api/v1/data/files/1").json())
    task = client.get(f"/api/v1/tasks/{push['task_execution_id']}").json()
    assert task["status"] == "SUCCESS" and task["task"] == "index_project"


@pytest.mark.parametrize("question,expected", [
    ("How many days of annual leave?", "leave_policy.md"),
    ("phishing email report", "it_security_policy.pdf"),
    ("ما هي مدة الاسترجاع؟", "return_policy_ar.md"),
    ("كم تكلفة الشحن؟", "shipping_faq_ar.txt"),
])
def test_search_finds_right_file(client, question, expected):
    hits = client.post("/api/v1/nlp/index/search/1", json={"text": question, "limit": 3}).json()
    assert hits[0]["filename"] == expected


def test_pdf_hits_carry_page(client):
    hits = client.post("/api/v1/nlp/index/search/1", json={"text": "phishing email report", "limit": 1}).json()
    assert hits[0]["page"] == 2


def test_answer_agent_mode(client, llm):
    a = client.post("/api/v1/nlp/index/answer/1", json={"text": "كم تكلفة الشحن؟"}).json()
    assert a["mode"] == "agent" and a["language"] == "ar"
    assert a["sources"][0]["cited"] and a["sources"][0]["filename"] == "shipping_faq_ar.txt"
    assert a["prompt_tokens"] == 170 and a["cost_usd"] > 0
    system = llm.requests[-2]["messages"][0]["content"]
    assert "أجب" in system  # Arabic question -> Arabic system prompt


def test_answer_simple_and_extractive(client):
    simple = client.post("/api/v1/nlp/index/answer/1", json={"text": "How long must passwords be?", "mode": "simple"}).json()
    assert simple["mode"] == "simple" and simple["sources"][0]["cited"]
    ext = client.post("/api/v1/nlp/index/answer/1", json={"text": "How long must passwords be?", "mode": "extractive"}).json()
    assert ext["mode"] == "extractive" and ext["answer"].startswith("No language model")


def test_stream_answer(client):
    with client.stream("POST", "/api/v1/nlp/index/answer/1/stream", json={"text": "What is the remote work rule?"}) as r:
        body = "".join(r.iter_text())
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in body.strip().split("\n\n")]
    assert events[0][0] == "sources" and events[-1][0] == "done"
    assert "".join(d for e, d in events if e == "token") == "From the passages [S1]."
    assert events[-1][1]["cited"] == ["S1"] and events[-1][1]["completion_tokens"] == 6


def test_stats_and_query_log(client):
    s = client.get("/api/v1/projects/1/stats").json()
    assert s["questions"] >= 4 and s["prompt_tokens"] > 0 and s["estimated_cost_usd"] > 0
    q = client.get("/api/v1/projects/1/queries?limit=2").json()
    assert len(q) == 2 and q[0]["channel"] in ("api", "stream")


def test_whatsapp_webhook(client):
    ok = client.get("/api/v1/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "42"})
    assert ok.text == "42"
    assert client.get("/api/v1/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "no", "hub.challenge": "1"}).status_code == 403

    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"id": "wamid.test1", "from": "201000000000", "type": "text", "text": {"body": "كم تكلفة الشحن؟"}}]}}]}]}
    raw = json.dumps(payload).encode()
    sig = "sha256=" + hmac.new(b"app-secret", raw, hashlib.sha256).hexdigest()
    assert client.post("/api/v1/webhooks/whatsapp", content=raw, headers={"X-Hub-Signature-256": "sha256=bad"}).status_code == 401
    r = client.post("/api/v1/webhooks/whatsapp", content=raw, headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"})
    assert r.json() == {"received": 1}
    again = client.post("/api/v1/webhooks/whatsapp", content=raw, headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"})
    assert again.json() == {"received": 0}  # Meta retry of the same message is ignored
    sent = client.app.state.whatsapp_sender.sent
    assert sent and sent[-1][0] == "201000000000" and "shipping_faq_ar.txt" in sent[-1][1]


def test_delete_file_removes_vectors(client):
    files = client.get("/api/v1/data/files/1").json()
    target = next(f for f in files if f["original_name"] == "shipping_faq_ar.txt")
    before = client.get("/api/v1/nlp/index/info/1").json()["vectors"]
    assert client.delete(f"/api/v1/data/files/1/{target['id']}").status_code == 204
    assert client.get("/api/v1/nlp/index/info/1").json()["vectors"] == before - target["num_chunks"]
    hits = client.post("/api/v1/nlp/index/search/1", json={"text": "كم تكلفة الشحن؟", "limit": 5}).json()
    assert all(h["filename"] != "shipping_faq_ar.txt" for h in hits)


def test_reset_reprocesses_everything(client):
    job = client.post("/api/v1/data/process-and-push/1", json={"do_reset": True, "chunk_size": 500, "overlap_size": 100}).json()
    assert job["result"]["processing"]["processed_files"] == 3
    assert job["result"]["indexing"]["inserted_vectors"] == job["result"]["processing"]["inserted_chunks"]


def test_projects_are_isolated(client):
    _upload(client, 7, ["leave_policy.md"])
    client.post("/api/v1/data/process-and-push/7", json={})
    hits = client.post("/api/v1/nlp/index/search/7", json={"text": "كم تكلفة الشحن؟", "limit": 5}).json()
    assert {h["filename"] for h in hits} == {"leave_policy.md"}
    assert client.delete("/api/v1/projects/7").status_code == 204
    assert client.get("/api/v1/nlp/index/info/7").json()["exists"] is False


def test_api_key_auth(settings, llm):
    secured = settings.model_copy(update={"api_keys": "k1,k2"})
    with TestClient(create_app(secured, generation=llm)) as c:
        assert c.get("/api/v1/projects").status_code == 401
        assert c.get("/api/v1/projects", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/api/v1/projects", headers={"X-API-Key": "k2"}).status_code == 200
        assert c.get("/api/v1/health").status_code == 200  # health stays open for load balancers


def test_metrics_endpoint(client):
    text = client.get("/metrics").text
    assert "rag_llm_tokens_total" in text and 'route="/api/v1/nlp/index/answer/{project_id}"' in text
