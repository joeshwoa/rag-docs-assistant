from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..controllers.projects import ProjectController, ProjectNotFound
from ..core.container import Container
from ..models.orm import QueryLog
from .deps import get_container, get_session, require_api_key
from .schemas import ProjectIn, ProjectOut

router = APIRouter(prefix="/api/v1/projects", tags=["projects"], dependencies=[Depends(require_api_key)])


@router.post("", response_model=ProjectOut, status_code=201)
async def create_project(body: ProjectIn, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    try:
        return await ProjectController(c).create(s, body.name, body.description)
    except IntegrityError:
        raise HTTPException(409, {"signal": "project_exists", "message": f"A project named {body.name!r} exists"}) from None


@router.get("", response_model=list[ProjectOut])
async def list_projects(s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    return await ProjectController(c).list(s)


@router.get("/{project_id}", response_model=ProjectOut)
async def get_project(project_id: int, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    try:
        return await ProjectController(c).get(s, project_id)
    except ProjectNotFound:
        raise HTTPException(404, {"signal": "project_not_found"}) from None


@router.delete("/{project_id}", status_code=204)
async def delete_project(project_id: int, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    try:
        await ProjectController(c).delete(s, project_id)
    except ProjectNotFound:
        raise HTTPException(404, {"signal": "project_not_found"}) from None


@router.get("/{project_id}/stats")
async def project_stats(project_id: int, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    """Files, chunks, index size, questions asked, tokens, estimated cost and latency."""
    try:
        return await ProjectController(c).stats(s, project_id)
    except ProjectNotFound:
        raise HTTPException(404, {"signal": "project_not_found"}) from None


@router.get("/{project_id}/queries")
async def recent_queries(project_id: int, limit: int = 20, s: AsyncSession = Depends(get_session)):
    rows = (await s.scalars(select(QueryLog).where(QueryLog.project_id == project_id)
                            .order_by(QueryLog.id.desc()).limit(min(limit, 200)))).all()
    return [{"id": r.id, "channel": r.channel, "question": r.question, "language": r.language, "mode": r.mode,
             "num_sources": r.num_sources, "tokens": r.prompt_tokens + r.completion_tokens, "cost_usd": r.cost_usd,
             "latency_ms": r.latency_ms, "created_at": r.created_at} for r in rows]
