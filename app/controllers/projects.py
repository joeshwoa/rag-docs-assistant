"""Projects = isolated document collections (one per client, department or use case)."""

import shutil
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.container import Container
from ..models.orm import Asset, Chunk, Project, QueryLog
from ..stores.vectordb.base import collection_name


class ProjectNotFound(Exception):
    pass


class ProjectController:
    def __init__(self, c: Container):
        self.c = c

    def files_dir(self, project_id: int) -> Path:
        path = Path(self.c.settings.files_dir) / str(project_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def collection(self, project_id: int) -> str:
        return collection_name(project_id, self.c.embedding.dim)

    async def create(self, session: AsyncSession, name: str, description: str | None = None) -> Project:
        project = Project(name=name, description=description)
        session.add(project)
        await session.commit()
        await session.refresh(project)
        return project

    async def get(self, session: AsyncSession, project_id: int) -> Project:
        project = await session.get(Project, project_id)
        if project is None:
            raise ProjectNotFound(project_id)
        return project

    async def get_or_create_default(self, session: AsyncSession, project_id: int) -> Project:
        project = await session.get(Project, project_id)
        if project is None:
            project = Project(id=project_id, name=f"project-{project_id}")
            session.add(project)
            await session.commit()
            # An explicit id does not move the serial sequence; keep it ahead so create() never collides.
            await session.execute(text("SELECT setval(pg_get_serial_sequence('projects', 'id'), (SELECT MAX(id) FROM projects))"))
            await session.commit()
        return project

    async def list(self, session: AsyncSession) -> list[Project]:
        return list((await session.scalars(select(Project).order_by(Project.id))).all())

    async def delete(self, session: AsyncSession, project_id: int) -> None:
        project = await self.get(session, project_id)
        await self.c.vectordb.delete_collection(self.collection(project_id))
        await session.delete(project)
        await session.commit()
        shutil.rmtree(Path(self.c.settings.files_dir) / str(project_id), ignore_errors=True)

    async def stats(self, session: AsyncSession, project_id: int) -> dict:
        await self.get(session, project_id)
        files = await session.scalar(select(func.count()).select_from(Asset).where(Asset.project_id == project_id))
        chunks = await session.scalar(select(func.count()).select_from(Chunk).where(Chunk.project_id == project_id))
        indexed = await session.scalar(select(func.count()).select_from(Chunk).where(Chunk.project_id == project_id, Chunk.indexed))
        q = await session.execute(
            select(func.count(QueryLog.id), func.coalesce(func.sum(QueryLog.prompt_tokens), 0),
                   func.coalesce(func.sum(QueryLog.completion_tokens), 0), func.coalesce(func.sum(QueryLog.cost_usd), 0.0),
                   func.coalesce(func.avg(QueryLog.latency_ms), 0.0))
            .where(QueryLog.project_id == project_id))
        n_q, p_tok, c_tok, cost, avg_ms = q.one()
        not_found = await session.scalar(select(func.count()).select_from(QueryLog)
                                         .where(QueryLog.project_id == project_id, QueryLog.num_sources == 0))
        return {
            "project_id": project_id,
            "files": files, "chunks": chunks, "indexed_chunks": indexed,
            "vector_index": await self.c.vectordb.collection_info(self.collection(project_id)),
            "questions": n_q, "questions_without_sources": not_found,
            "prompt_tokens": int(p_tok), "completion_tokens": int(c_tok),
            "estimated_cost_usd": round(float(cost), 6), "avg_latency_ms": round(float(avg_ms), 1),
        }
