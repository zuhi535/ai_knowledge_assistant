from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.rag import llm as llm_module
from app.rag.llm import LLMUnavailableError
from app.rag.prompt import NO_ANSWER_TEXT

BACKUP_TEXT = "A szerver biztonsági mentése naponta éjjel történik."
QUESTION = "Mikor történik a szerver biztonsági mentése?"


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.reply: Callable[[list[dict[str, str]]], str] = lambda messages: "Rendben."

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.reply(messages)


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    fake = FakeLLM()
    monkeypatch.setattr(llm_module, "get_llm_client", lambda: fake)
    return fake


def _upload(client: TestClient, name: str, text: str) -> str:
    response = client.post(
        "/api/documents", files={"file": (name, text.encode("utf-8"), "text/plain")}
    )
    assert response.status_code == 202
    return str(response.json()["id"])


def test_ask_returns_answer_with_cited_sources(client: TestClient, fake_llm: FakeLLM) -> None:
    document_id = _upload(client, "biztonsag.txt", BACKUP_TEXT)
    fake_llm.reply = lambda messages: "A mentés éjjel történik [1]."
    try:
        response = client.post("/api/ask", json={"question": QUESTION, "min_score": 0.2})

        assert response.status_code == 200
        body = response.json()
        assert body["answered"] is True
        assert body["sources"][0]["ref"] == 1
        assert body["sources"][0]["filename"] == "biztonsag.txt"
        # A forrásszöveg bekerült a modellnek küldött promptba.
        assert "biztonsági mentése" in fake_llm.calls[0][-1]["content"]
    finally:
        client.delete(f"/api/documents/{document_id}")


def test_irrelevant_question_does_not_call_llm(client: TestClient, fake_llm: FakeLLM) -> None:
    document_id = _upload(client, "biztonsag.txt", BACKUP_TEXT)
    try:
        response = client.post("/api/ask", json={"question": "kávé recept süti", "min_score": 0.5})

        body = response.json()
        assert body["answered"] is False
        assert body["answer"] == NO_ANSWER_TEXT
        assert body["sources"] == []
        assert fake_llm.calls == []
    finally:
        client.delete(f"/api/documents/{document_id}")


def test_model_refusal_is_reported_as_unanswered(client: TestClient, fake_llm: FakeLLM) -> None:
    document_id = _upload(client, "biztonsag.txt", BACKUP_TEXT)
    fake_llm.reply = lambda messages: NO_ANSWER_TEXT
    try:
        response = client.post("/api/ask", json={"question": QUESTION, "min_score": 0.2})

        body = response.json()
        assert body["answered"] is False
        assert body["sources"] == []
    finally:
        client.delete(f"/api/documents/{document_id}")


def test_llm_unavailable_returns_503(client: TestClient, fake_llm: FakeLLM) -> None:
    document_id = _upload(client, "biztonsag.txt", BACKUP_TEXT)

    def unavailable(messages: list[dict[str, str]]) -> str:
        raise LLMUnavailableError("Az Ollama nem érhető el.")

    fake_llm.reply = unavailable
    try:
        response = client.post("/api/ask", json={"question": QUESTION, "min_score": 0.2})

        assert response.status_code == 503
        assert "Ollama" in response.json()["detail"]
    finally:
        client.delete(f"/api/documents/{document_id}")


def test_long_document_is_summarized_with_map_reduce(client: TestClient, fake_llm: FakeLLM) -> None:
    document_id = _upload(
        client, "hosszu.txt", "A projekt célja egy dokumentumkérdező rendszer. " * 400
    )
    fake_llm.reply = lambda messages: "Összefoglaló pont."
    try:
        response = client.post(f"/api/documents/{document_id}/summary")

        assert response.status_code == 200
        body = response.json()
        assert body["sections"] > 1
        assert body["truncated"] is False
        # szakaszonként egy "map" hívás + egy záró "reduce" hívás
        assert len(fake_llm.calls) == body["sections"] + 1
    finally:
        client.delete(f"/api/documents/{document_id}")


def test_summary_of_missing_document_returns_404(client: TestClient, fake_llm: FakeLLM) -> None:
    response = client.post("/api/documents/00000000-0000-0000-0000-000000000000/summary")

    assert response.status_code == 404
