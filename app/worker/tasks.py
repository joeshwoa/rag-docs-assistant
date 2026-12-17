"""Celery tasks. Each runs the async pipeline in its own event loop with a fresh container."""

import asyncio
import logging

from ..core.container import build_container
from ..core.idempotency import IdempotencyManager
from . import pipeline
from .celery_app import celery_app

log = logging.getLogger(__name__)
RETRY = dict(autoretry_for=(ConnectionError, TimeoutError), retry_backoff=True, retry_kwargs={"max_retries": 3})


async def _run(task_name: str, args: dict, record_id: int | None, celery_task_id: str | None) -> dict:
    c = await build_container(worker=True)
    try:
        return await pipeline.execute_tracked(c, task_name, args, record_id, celery_task_id)
    finally:
        await c.close()


@celery_app.task(bind=True, name="tasks.process_files", **RETRY)
def process_files(self, args: dict, record_id: int | None = None) -> dict:
    return asyncio.run(_run(pipeline.PROCESS, args, record_id, self.request.id))


@celery_app.task(bind=True, name="tasks.index_project", **RETRY)
def index_project(self, args: dict, record_id: int | None = None) -> dict:
    return asyncio.run(_run(pipeline.INDEX, args, record_id, self.request.id))


@celery_app.task(bind=True, name="tasks.process_and_index", **RETRY)
def process_and_index(self, args: dict, record_id: int | None = None) -> dict:
    return asyncio.run(_run(pipeline.WORKFLOW, args, record_id, self.request.id))


async def _cleanup() -> int:
    c = await build_container(worker=True)
    try:
        async with c.sessions() as session:
            return await IdempotencyManager(session).cleanup(c.settings.task_records_retention_hours)
    finally:
        await c.close()


@celery_app.task(name="tasks.cleanup_task_records")
def cleanup_task_records() -> dict:
    deleted = asyncio.run(_cleanup())
    log.info("deleted %d old task records", deleted)
    return {"deleted": deleted}


TASKS = {pipeline.PROCESS: process_files, pipeline.INDEX: index_project, pipeline.WORKFLOW: process_and_index}
