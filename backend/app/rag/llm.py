from functools import lru_cache
from typing import Protocol

import httpx

from app.core.config import get_settings

Message = dict[str, str]


class LLMError(Exception):
    """Az LLM-hívás sikertelen. Az üzenet közvetlenül a felhasználónak szól."""


class LLMUnavailableError(LLMError):
    pass


class LLMClient(Protocol):
    def chat(self, messages: list[Message]) -> str: ...


class OllamaClient:
    """Az Ollama /api/chat végpontját hívja (nem streamelt válasz)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        num_ctx: int,
        timeout_seconds: float,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._options = {"temperature": temperature, "num_ctx": num_ctx}
        self._timeout = httpx.Timeout(timeout_seconds, connect=5.0)

    def chat(self, messages: list[Message]) -> str:
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": self._options,
        }
        try:
            response = httpx.post(f"{self._base_url}/api/chat", json=payload, timeout=self._timeout)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                "Az Ollama nem érhető el. Indítsd el az Ollama alkalmazást."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                "A modell nem válaszolt időben. Próbáld újra, vagy kisebb modellt használj."
            ) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise LLMUnavailableError(
                    f"A(z) {self._model} modell nincs letöltve (ollama pull {self._model})."
                ) from exc
            raise LLMError(f"Az Ollama hibát jelzett ({exc.response.status_code}).") from exc

        content = response.json().get("message", {}).get("content", "")
        return str(content).strip()


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_num_ctx,
        timeout_seconds=settings.llm_timeout_seconds,
    )
