import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ..controllers.nlp import NLPController
from ..controllers.projects import ProjectController, ProjectNotFound
from ..core.container import Container
from ..worker import pipeline
from .deps import get_container, get_session, require_api_key
from .jobs import dispatch
from .schemas import AnswerRequest, JobOut, PushRequest, SearchRequest

router = APIRouter(prefix="/api/v1/nlp", tags=["nlp"], dependencies=[Depends(require_api_key)])


@router.post("/index/push/{project_id}", response_model=JobOut)
async def index_push(project_id: int, body: PushRequest, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    """Embed chunks that are not indexed yet and push them to the vector DB."""
    await _project(c, s, project_id)
    return await dispatch(c, s, pipeline.INDEX, {"project_id": project_id, "do_reset": body.do_reset}, body.background)


@router.get("/index/info/{project_id}")
async def index_info(project_id: int, c: Container = Depends(get_container)):
    return await NLPController(c).index_info(project_id)


@router.post("/index/search/{project_id}")
async def index_search(project_id: int, body: SearchRequest, c: Container = Depends(get_container)):
    hits = await NLPController(c).search(project_id, body.text, body.limit)
    return [{"chunk_id": h.chunk_id, "score": round(h.score, 5), "text": h.text, **h.metadata} for h in hits]


@router.post("/index/answer/{project_id}")
async def index_answer(project_id: int, body: AnswerRequest, s: AsyncSession = Depends(get_session), c: Container = Depends(get_container)):
    """Answer with cited sources. mode: agent (tool calling), simple (retrieve then generate) or extractive."""
    await _project(c, s, project_id)
    try:
        return (await NLPController(c).answer(s, project_id, body.text, body.limit, body.mode)).to_dict()
    except Exception as exc:  # provider errors: bad key, rate limit, model without tool support...
        raise HTTPException(502, {"signal": "llm_error", "message": f"{type(exc).__name__}: {exc}"}) from exc


@router.post("/index/answer/{project_id}/stream")
async def index_answer_stream(project_id: int, body: AnswerRequest, s: AsyncSession = Depends(get_session),
                              c: Container = Depends(get_container)):
    """Server-Sent Events: `sources` first, then `token` deltas, then `done` with usage and cost."""
    await _project(c, s, project_id)

    async def events():
        try:
            async for ev in NLPController(c).stream_answer(s, project_id, body.text, body.limit):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False, default=str)}\n\n"
        except Exception as exc:  # noqa: BLE001 - report errors in-band, the HTTP status is already sent
            yield f"event: error\ndata: {json.dumps({'message': f'{type(exc).__name__}: {exc}'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _project(c, s, project_id):
    try:
        return await ProjectController(c).get(s, project_id)
    except ProjectNotFound:
        raise HTTPException(404, {"signal": "project_not_found"}) from None
