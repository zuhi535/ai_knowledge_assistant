from fastapi.testclient import TestClient

CONTENT = ("A projekt célja egy dokumentumkérdező rendszer. " * 80).encode("utf-8")


def test_upload_process_list_and_delete(client: TestClient) -> None:
    response = client.post("/api/documents", files={"file": ("teszt.txt", CONTENT, "text/plain")})
    assert response.status_code == 202
    document_id = response.json()["id"]

    try:
        # A TestClient a háttérfeladatot a kérés végéig lefuttatja.
        details = client.get(f"/api/documents/{document_id}").json()
        assert details["status"] == "ready"
        assert details["filename"] == "teszt.txt"

        chunks = client.get(f"/api/documents/{document_id}/chunks").json()
        assert len(chunks) > 1
        assert chunks[0]["chunk_index"] == 0

        listed = client.get("/api/documents").json()
        assert document_id in {d["id"] for d in listed}
    finally:
        assert client.delete(f"/api/documents/{document_id}").status_code == 204

    assert client.get(f"/api/documents/{document_id}").status_code == 404


def test_unsupported_file_type_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/documents", files={"file": ("kep.png", b"nem szoveg", "image/png")}
    )

    assert response.status_code == 415


def test_empty_file_is_rejected(client: TestClient) -> None:
    response = client.post("/api/documents", files={"file": ("ures.txt", b"", "text/plain")})

    assert response.status_code == 400
