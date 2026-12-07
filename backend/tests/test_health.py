from fastapi.testclient import TestClient

from app.core.config import get_settings


def test_health_endpoint_returns_service_statuses(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"]["status"] in {"ok", "error"}
    assert body["ollama"]["status"] in {"ok", "error"}


def test_settings_load_defaults() -> None:
    settings = get_settings()

    assert settings.ollama_model
    assert settings.database_url.startswith("postgresql")
