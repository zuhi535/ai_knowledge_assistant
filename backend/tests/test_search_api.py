from fastapi.testclient import TestClient

BACKUP_TEXT = "A szerver biztonsági mentése naponta éjjel történik."
LEAVE_TEXT = "Az éves szabadságot a munkavállalók januárban kérhetik."


def _upload(client: TestClient, name: str, text: str) -> str:
    response = client.post(
        "/api/documents", files={"file": (name, text.encode("utf-8"), "text/plain")}
    )
    assert response.status_code == 202
    return str(response.json()["id"])


def _search(client: TestClient, query: str, **extra: object) -> list[dict[str, object]]:
    response = client.post("/api/search", json={"query": query, "min_score": 0.3, **extra})
    assert response.status_code == 200
    return list(response.json()["hits"])


def test_search_finds_relevant_document_filters_and_respects_delete(
    client: TestClient,
) -> None:
    backup_id = _upload(client, "biztonsag.txt", BACKUP_TEXT)
    leave_id = _upload(client, "szabadsag.txt", LEAVE_TEXT)

    try:
        hits = _search(client, "szerver biztonsági mentése")
        assert hits[0]["filename"] == "biztonsag.txt"
        assert hits[0]["page_number"] is None
        assert all(hit["filename"] != "szabadsag.txt" for hit in hits)

        # Dokumentumszűrés: a másik dokumentumban nincs releváns találat.
        assert _search(client, "szerver biztonsági mentése", document_ids=[leave_id]) == []

        # Lényegtelen kérdés: nincs találat a küszöb felett.
        assert _search(client, "kávé recept süti") == []
    finally:
        client.delete(f"/api/documents/{backup_id}")
        client.delete(f"/api/documents/{leave_id}")

    # Törlés után a vektorok is eltűntek az indexből.
    assert _search(client, "szerver biztonsági mentése") == []


def test_too_short_query_is_rejected(client: TestClient) -> None:
    response = client.post("/api/search", json={"query": "a"})

    assert response.status_code == 422
