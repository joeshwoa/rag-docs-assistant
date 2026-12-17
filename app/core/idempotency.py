"""Background-job records: stop duplicate in-flight jobs and keep a status trail."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.orm import TaskExecution

IN_FLIGHT = ("PENDING", "STARTED")


def args_hash(task_name: str, args: dict) -> str:
    return hashlib.sha256(json.dumps({"task": task_name, **args}, sort_keys=True, default=str).encode()).hexdigest()


class IdempotencyManager:
    def __init__(self, session: AsyncSession, window_minutes: int = 30):
        self.session = session
        self.window = timedelta(minutes=window_minutes)

    async def find_in_flight(self, task_name: str, args: dict) -> TaskExecution | None:
        """Same job (same args) already queued or running recently?"""
        since = datetime.now(UTC) - self.window
        return await self.session.scalar(
            select(TaskExecution).where(TaskExecution.args_hash == args_hash(task_name, args),
                                        TaskExecution.status.in_(IN_FLIGHT), TaskExecution.created_at >= since)
            .order_by(TaskExecution.id.desc()).limit(1))

    async def create(self, task_name: str, args: dict, celery_task_id: str | None = None, status: str = "PENDING") -> TaskExecution:
        rec = TaskExecution(task_name=task_name, args_hash=args_hash(task_name, args), args=args,
                            celery_task_id=celery_task_id, status=status)
        self.session.add(rec)
        await self.session.commit()
        await self.session.refresh(rec)
        return rec

    async def set_status(self, rec_id: int, status: str, result: dict | None = None, celery_task_id: str | None = None) -> None:
        rec = await self.session.get(TaskExecution, rec_id)
        if rec is None:
            return
        rec.status = status
        if celery_task_id:
            rec.celery_task_id = celery_task_id
        if result is not None:
            rec.result = result
        if status in ("SUCCESS", "FAILURE"):
            rec.finished_at = datetime.now(UTC)
        await self.session.commit()

    async def cleanup(self, older_than_hours: int) -> int:
        cutoff = datetime.now(UTC) - timedelta(hours=older_than_hours)
        res = await self.session.execute(delete(TaskExecution).where(TaskExecution.created_at < cutoff,
                                                                     TaskExecution.status.not_in(IN_FLIGHT)))
        await self.session.commit()
        return res.rowcount or 0
