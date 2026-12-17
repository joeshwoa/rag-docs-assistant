"""Run a pipeline step inline, or queue it on Celery with in-flight deduplication."""

from fastapi import HTTPException

from ..core.container import Container
from ..core.idempotency import IdempotencyManager
from ..worker import pipeline
from .schemas import JobOut


async def dispatch(c: Container, session, task_name: str, args: dict, background: bool | None) -> JobOut:
    use_celery = bool(c.settings.celery_broker_url) if background is None else background
    if use_celery and not c.settings.celery_broker_url:
        raise HTTPException(400, {"signal": "celery_not_configured", "message": "Set CELERY_BROKER_URL to run jobs in the background"})

    idem = IdempotencyManager(session, c.settings.idempotency_window_minutes)
    if not use_celery:
        result = await pipeline.execute_tracked(c, task_name, args, record_id=None)
        return JobOut(task_execution_id=result.pop("task_execution_id"), status="SUCCESS", result=result)

    existing = await idem.find_in_flight(task_name, args)
    if existing:
        return JobOut(task_execution_id=existing.id, status=existing.status, celery_task_id=existing.celery_task_id, deduplicated=True)

    from ..worker.tasks import TASKS  # imported lazily: the API process only needs Celery when it queues

    record = await idem.create(task_name, args)
    async_result = TASKS[task_name].apply_async(kwargs={"args": args, "record_id": record.id})
    await idem.set_status(record.id, "PENDING", celery_task_id=async_result.id)
    return JobOut(task_execution_id=record.id, status="PENDING", celery_task_id=async_result.id)
