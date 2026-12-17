"""Builds the shared services once (API lifespan or Celery worker) and hands them around."""

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ..stores.llm.base import EmbeddingProvider, GenerationProvider
from ..stores.llm.factory import LLMProviderFactory
from ..stores.vectordb.base import VectorDB
from ..stores.vectordb.factory import VectorDBProviderFactory
from ..templates.parser import TemplateParser
from .config import Settings, get_settings
from .db import make_engine, make_session_factory

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    sessions: async_sessionmaker[AsyncSession]
    generation: GenerationProvider | None
    embedding: EmbeddingProvider
    vectordb: VectorDB
    templates: TemplateParser

    async def close(self) -> None:
        await self.vectordb.close()
        await self.engine.dispose()


async def build_container(settings: Settings | None = None, *, worker: bool = False,
                          generation: GenerationProvider | None = None,
                          embedding: EmbeddingProvider | None = None) -> Container:
    s = settings or get_settings()
    engine = make_engine(s.database_url, worker=worker)
    llm = LLMProviderFactory(s)
    vectordb = VectorDBProviderFactory(s, engine).create()
    await vectordb.connect()
    gen = generation if generation is not None else llm.generation()
    if gen is None:
        log.warning("No generation backend configured: answers run in extractive mode")
    return Container(
        settings=s,
        engine=engine,
        sessions=make_session_factory(engine),
        generation=gen,
        embedding=embedding or llm.embedding(),
        vectordb=vectordb,
        templates=TemplateParser(s.primary_lang, s.default_lang),
    )
