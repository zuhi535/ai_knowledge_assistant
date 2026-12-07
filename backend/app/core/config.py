from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# A projekt gyökere: backend/app/core/config.py -> három szinttel feljebb a backend,
# eggyel feljebb a repó gyökere. Az .env a repó gyökerében van.
ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Az alkalmazás összes beállítása egy helyen, környezeti változókból."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Knowledge Assistant"
    debug: bool = False
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+psycopg://knowledge:knowledge_dev_password@localhost:5432/knowledge_assistant"
    )

    upload_dir: Path = ROOT_DIR / "data" / "uploads"
    chroma_dir: Path = ROOT_DIR / "data" / "chroma"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    embedding_model: str = "intfloat/multilingual-e5-base"

    max_upload_mb: int = 25
    chunk_size: int = 900
    chunk_overlap: int = 150

    chroma_collection: str = "chunks"
    embedding_batch_size: int = 16
    retrieval_top_k: int = 5
    # Kiindulási érték, valódi dokumentumokon kalibrálandó (lásd 5A.4).
    min_relevance_score: float = 0.80

    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_timeout_seconds: float = 300.0
    summary_section_chars: int = 5000
    summary_max_sections: int = 8

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


@lru_cache
def get_settings() -> Settings:
    """Gyorsítótárazott beállításobjektum (FastAPI-függőségként is használható)."""
    return Settings()
