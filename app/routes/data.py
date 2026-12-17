from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from ..controllers.data import DataController, UploadError
from ..controllers.projects import ProjectController
from ..core.container import Container
from ..worker import pipeline
from .deps import get_container, get_session, require_api_key
from .jobs import dispatch
from .schemas import AssetOut, JobOut, ProcessRequest, UploadResult

router = APIRouter(prefix="/api/v1/data", tags=["data"], dependencies=[Depends(require_api_key)])


@router.post("/upload/{project_id}", response_model=list[UploadResult])
async def upload(project_id: int, files: list[UploadFile] = File(...), s: AsyncSession = Depends(get_session),
                 c: Container = Depends(get_container)):
    """Upload one or more files. The project is created if it does not exist yet."""
    await ProjectController(c).get_or_create_default(s, project_id)
    ctrl, results = DataController(c), []
    for f in files:
        try:
            asset, created = await ctrl.save_upload(s, project_id, f)
            results.append(UploadResult(filename=f.filename, signal="file_uploaded" if created else "file_duplicate", file_id=asset.id))
        except UploadError as e:
            results.append(UploadResult(filename=f.filename or "", signal=e.signal, message=e.message))
    return results


@router.get("/files/{project_id}", response_model=list[AssetOut])
async def list_files(project_id: int, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    return await DataController(c).list_assets(s, project_id)


@router.delete("/files/{project_id}/{file_id}", status_code=204)
async def delete_file(project_id: int, file_id: int, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    if not await DataController(c).delete_asset(s, project_id, file_id):
        raise HTTPException(404, {"signal": "file_not_found"})


def _args(project_id: int, body: ProcessRequest) -> dict:
    return {"project_id": project_id, "file_id": body.file_id, "chunk_size": body.chunk_size,
            "overlap": body.overlap_size, "do_reset": body.do_reset}


async def _run(c, s, task, project_id, body) -> JobOut:
    await ProjectController(c).get_or_create_default(s, project_id)
    try:
        return await dispatch(c, s, task, _args(project_id, body), body.background)
    except UploadError as e:
        raise HTTPException(e.status, {"signal": e.signal, "message": e.message}) from None


@router.post("/process/{project_id}", response_model=JobOut)
async def process(project_id: int, body: ProcessRequest, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    """Split files into chunks (all files, or one with file_id). do_reset re-chunks from scratch."""
    return await _run(c, s, pipeline.PROCESS, project_id, body)


@router.post("/process-and-push/{project_id}", response_model=JobOut)
async def process_and_push(project_id: int, body: ProcessRequest, s: AsyncSession = Depends(get_session),
                           c: Container = Depends(get_container)):
    """Process files and push their vectors to the index in one job."""
    return await _run(c, s, pipeline.WORKFLOW, project_id, body)
