from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.orm import TaskExecution
from .deps import get_session, require_api_key

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"], dependencies=[Depends(require_api_key)])


@router.get("/{task_execution_id}")
async def task_status(task_execution_id: int, s: AsyncSession = Depends(get_session)):
    rec = await s.get(TaskExecution, task_execution_id)
    if rec is None:
        raise HTTPException(404, {"signal": "task_not_found"})
    return {"task_execution_id": rec.id, "task": rec.task_name, "status": rec.status, "celery_task_id": rec.celery_task_id,
            "args": rec.args, "result": rec.result, "created_at": rec.created_at, "finished_at": rec.finished_at}
