import logging

import httpx
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.schemas.health import HealthResponse, ServiceStatus

logger = logging.getLogger(__name__)


def check_database(db: Session) -> ServiceStatus:
    try:
        db.execute(text("SELECT 1"))
        return ServiceStatus(status="ok")
    except Exception as exc:
        logger.warning("Adatbázis-ellenőrzés sikertelen: %s", exc)
        return ServiceStatus(status="error", detail=type(exc).__name__)


async def check_ollama(settings: Settings) -> ServiceStatus:
    """Elérhető-e az Ollama, és letöltöttük-e a beállított modellt."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            response.raise_for_status()
        models = [m["name"] for m in response.json().get("models", [])]
        if settings.ollama_model not in models:
            return ServiceStatus(
                status="error",
                detail=f"A(z) {settings.ollama_model} modell nincs letöltve (ollama pull).",
            )
        return ServiceStatus(status="ok")
    except Exception as exc:
        logger.warning("Ollama-ellenőrzés sikertelen: %s", exc)
        return ServiceStatus(status="error", detail=type(exc).__name__)


async def get_health(db: Session, settings: Settings) -> HealthResponse:
    database = check_database(db)
    ollama = await check_ollama(settings)
    overall = "ok" if database.status == "ok" and ollama.status == "ok" else "degraded"
    return HealthResponse(status=overall, database=database, ollama=ollama)
