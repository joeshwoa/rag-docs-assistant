"""FastAPI application factory."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import __version__
from .core.config import Settings, get_settings
from .core.container import build_container
from .core.metrics import setup_metrics
from .routes import base, data, nlp, projects, tasks, webhooks


def create_app(settings: Settings | None = None, **container_overrides) -> FastAPI:
    s = settings or get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = await build_container(s, **container_overrides)
        yield
        await app.state.container.close()

    app = FastAPI(title=s.app_name, version=__version__, lifespan=lifespan,
                  description="Bilingual (Arabic/English) RAG over company documents: upload, process, index, search and "
                              "answer with cited sources. Backends are pluggable (LLM, embeddings, vector DB).")
    for r in (base, projects, data, nlp, tasks, webhooks):
        app.include_router(r.router)
    setup_metrics(app, s.metrics_path)
    app.mount("/ui", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    return app


app = create_app()
