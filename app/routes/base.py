from fastapi import APIRouter, Depends
from fastapi.responses import RedirectResponse
from sqlalchemy import text

from .. import __version__
from ..core.container import Container
from .deps import get_container

router = APIRouter(tags=["base"])


@router.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui/")


@router.get("/api/v1/health")
async def health(c: Container = Depends(get_container)):
    try:
        async with c.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        db = True
    except Exception:  # noqa: BLE001 - health must not raise
        db = False
    s = c.settings
    return {
        "status": "ok" if db else "degraded",
        "version": __version__,
        "database": db,
        "vector_db": c.vectordb.name,
        "embedding": f"{c.embedding.name}:{c.embedding.model}",
        "generation": f"{c.generation.name}:{c.generation.model}" if c.generation else "none (extractive mode)",
        "answer_mode": s.answer_mode if c.generation else "extractive",
        "background_jobs": "celery" if s.celery_broker_url else "inline",
        "auth": bool(s.api_key_set),
    }
