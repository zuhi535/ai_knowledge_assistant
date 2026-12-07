from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


class Embedder:
    """Szövegekből normalizált vektorokat készít (helyben, CPU-n)."""

    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        self._model = SentenceTransformer(model_name, device="cpu")
        self._batch_size = batch_size
        # Az E5-családnak előtag kell a jó minőséghez, más modelleknél nem.
        uses_prefix = "e5" in model_name.lower()
        self._passage_prefix = "passage: " if uses_prefix else ""
        self._query_prefix = "query: " if uses_prefix else ""

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([self._passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._query_prefix + text])[0]


@lru_cache
def get_embedder() -> Embedder:
    """Lusta betöltés: a modell az első használatkor töltődik be, nem az induláskor."""
    settings = get_settings()
    return Embedder(settings.embedding_model, settings.embedding_batch_size)
