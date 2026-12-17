"""Settings from environment variables (or .env). One place for every knob."""

import os
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # RAG_ENV_FILE="" disables the .env file (the test suite does this so local secrets never leak in).
    model_config = SettingsConfigDict(env_file=os.environ.get("RAG_ENV_FILE", ".env") or None, env_file_encoding="utf-8", extra="ignore")

    app_name: str = "RAG Docs Assistant"
    log_level: str = "INFO"
    # Comma-separated API keys. Empty = no auth (local dev). Clients send X-API-Key.
    api_keys: str = ""

    # ---------- Database (metadata: projects, assets, chunks, tasks, query logs) ----------
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"

    # ---------- Files ----------
    files_dir: str = "data/files"
    file_allowed_extensions: list[str] = [".pdf", ".txt", ".md", ".markdown"]
    file_max_size_mb: int = 20
    file_read_chunk_bytes: int = 512 * 1024
    chunk_size: int = 800
    chunk_overlap: int = 150

    # ---------- Generation (chat) backend ----------
    # openai = any OpenAI-compatible API (OpenAI, OpenRouter, Ollama, vLLM, Groq...); cohere; none
    generation_backend: str = "openai"
    generation_base_url: str = "https://openrouter.ai/api/v1"
    generation_api_key: str = ""
    generation_model: str = "openai/gpt-4o-mini"
    generation_temperature: float = 0.1
    generation_max_tokens: int = 700
    input_max_characters: int = 2000

    # ---------- Embedding backend ----------
    # openai | cohere | local (sentence-transformers) | hash (offline, tests only)
    embedding_backend: str = "openai"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    cohere_api_key: str = ""
    cohere_base_url: str = "https://api.cohere.com"

    # ---------- Vector DB ----------
    vector_db_backend: str = "pgvector"  # pgvector | qdrant
    vector_db_distance: str = "cosine"  # cosine | dot
    # pgvector: build the HNSW index once a collection has this many vectors (small sets scan faster).
    pgvector_index_threshold: int = 100
    qdrant_url: str = ""  # e.g. http://qdrant:6333 ; empty = embedded local storage
    qdrant_path: str = "data/qdrant"
    hybrid_search: bool = True  # pgvector only: fuse vector + full-text ranking

    # ---------- Answering ----------
    answer_mode: str = "agent"  # agent (tool calling) | simple (retrieve then prompt) | extractive
    agent_max_tool_rounds: int = 3
    top_k: int = 5
    primary_lang: str = "ar"
    default_lang: str = "en"
    # Optional price per 1M tokens, used to estimate cost per answer (USD).
    price_input_per_mtok: float = 0.15
    price_output_per_mtok: float = 0.60

    # ---------- Background jobs ----------
    celery_broker_url: str = ""  # empty = run processing inline in the API process
    celery_result_backend: str = ""
    celery_task_time_limit: int = 600
    celery_worker_concurrency: int = 2
    task_records_retention_hours: int = 24 * 7
    idempotency_window_minutes: int = 30

    # ---------- Observability ----------
    metrics_path: str = "/metrics"

    # ---------- WhatsApp Cloud API ----------
    whatsapp_verify_token: str = ""
    whatsapp_app_secret: str = ""
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_project_id: int = 1
    whatsapp_graph_url: str = "https://graph.facebook.com/v21.0"

    @field_validator("file_allowed_extensions", mode="before")
    @classmethod
    def _split_ext(cls, v):
        if isinstance(v, str) and not v.strip().startswith("["):
            return [x.strip().lower() for x in v.split(",") if x.strip()]
        return v

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def sync_database_url(self) -> str:
        """psycopg URL for Alembic and plain-SQL vector work."""
        return self.database_url.replace("+asyncpg", "+psycopg")


@lru_cache
def get_settings() -> Settings:
    return Settings()
