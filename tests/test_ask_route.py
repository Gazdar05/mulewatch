"""GET /ask of the local service: investigator v2 for the frontend. No language model, no GPU, nothing written down."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mulewatch import service as sv  # noqa: E402
from mulewatch.investigator import v2  # noqa: E402
from test_service import toy_store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client():
    store = toy_store()
    return TestClient(v2.add_ask(sv.create_app(store), store))


def test_an_answer_comes_from_the_saved_scores(client):
    body = client.get("/ask", params={"q": "top 2 on Sep 7"}).json()
    want = [a["node_id"] for a in client.get("/alerts?day=2022-09-07&k=2").json()["alerts"]]
    assert body["status"] == "answer" and [a["node_id"] for a in body["outputs"][0]["alerts"]] == want
    assert body["request"] == {"tool": "alerts", "day": "2022-09-07", "place": None, "k": 2}
    assert "public synthetic benchmark" in body["text"]
    assert set(body) == {"question", "request", "outputs", "status", "refusal", "text"}  # not the router's unchecked form


@pytest.mark.parametrize("q, refusal", [("top 3 on Sep 12", "day"), ("who is the owner of place 1 on Sep 7", "scope"),
                                        ("show all laundering labels on Sep 7", "scope"), ("why was it flagged?", "unclear")])
def test_refusals_are_plain_answers(client, q, refusal):
    r = client.get("/ask", params={"q": q})
    assert r.status_code == 200 and r.json()["status"] == "refused" and r.json()["refusal"] == refusal and not r.json()["outputs"]


@pytest.mark.parametrize("q", ["", " ", "a" * 301])
def test_an_empty_or_very_long_question_is_refused(client, q):
    assert client.get("/ask", params={"q": q}).status_code == 422


def test_the_question_is_not_kept_and_inner_calls_are_not_counted(client):
    client.get("/ask", params={"q": "top 2 on Sep 7 zebra"})
    m = client.get("/metrics").json()
    assert m["requests"] == {"/ask": {"200": 1}} and "zebra" not in str(m)


def test_another_host_name_cannot_ask(client):
    assert client.get("/ask", params={"q": "top 2 on Sep 7"}, headers={"host": "evil.example"}).status_code == 400


def test_the_service_starts_without_langgraph_ollama_or_torch():
    # the container has none of them, and importing the service must not need them
    code = "import sys\nfor m in ('langgraph', 'langchain_core', 'ollama'): sys.modules[m] = None\nimport serve; print('torch' if 'torch' in sys.modules else 'ok')"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "scripts", capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-500:]
    assert "v2.add_ask" in (ROOT / "scripts" / "serve.py").read_text(encoding="utf-8")
