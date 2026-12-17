import os
from pathlib import Path

import pytest

os.environ["RAG_ENV_FILE"] = ""  # ignore any local .env: tests set everything explicitly

TEST_DB = os.environ.get("TEST_DATABASE_URL")  # e.g. postgresql+asyncpg://rag:rag@localhost:5432/rag_test
SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


def reset_database(url: str) -> None:
    """Wipe the test database and run every Alembic migration from scratch."""
    import psycopg
    from alembic import command
    from alembic.config import Config

    from app.core.config import get_settings

    with psycopg.connect(url.replace("postgresql+asyncpg", "postgresql"), autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
    os.environ["DATABASE_URL"] = url
    get_settings.cache_clear()
    command.upgrade(Config(str(Path(__file__).resolve().parent.parent / "alembic.ini")), "head")


@pytest.fixture(scope="session")
def test_db_url():
    if not TEST_DB:
        pytest.skip("TEST_DATABASE_URL not set (integration tests need PostgreSQL + pgvector)")
    reset_database(TEST_DB)
    return TEST_DB
