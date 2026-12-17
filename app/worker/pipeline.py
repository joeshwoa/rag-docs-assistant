"""The data pipeline (process files -> push vectors). Called inline by the API or by Celery workers."""

from ..controllers.data import DataController
from ..controllers.nlp import NLPController
from ..core.container import Container
from ..core.idempotency import IdempotencyManager

PROCESS = "process_files"
INDEX = "index_project"
WORKFLOW = "process_and_index"


async def run_process(c: Container, project_id: int, file_id: int | None = None, chunk_size: int | None = None,
                      overlap: int | None = None, do_reset: bool = False) -> dict:
    async with c.sessions() as session:
        return await DataController(c).process(session, project_id, file_id, chunk_size, overlap, do_reset)


async def run_index(c: Container, project_id: int, do_reset: bool = False) -> dict:
    async with c.sessions() as session:
        return await NLPController(c).index_push(session, project_id, do_reset)


async def run_workflow(c: Container, project_id: int, file_id: int | None = None, chunk_size: int | None = None,
                       overlap: int | None = None, do_reset: bool = False) -> dict:
    processed = await run_process(c, project_id, file_id, chunk_size, overlap, do_reset)
    indexed = await run_index(c, project_id, do_reset=False)
    return {"project_id": project_id, "processing": processed, "indexing": indexed}


RUNNERS = {PROCESS: run_process, INDEX: run_index, WORKFLOW: run_workflow}


async def execute_tracked(c: Container, task_name: str, args: dict, record_id: int | None, celery_task_id: str | None = None) -> dict:
    """Run a pipeline step and keep its TaskExecution record in sync."""
    async with c.sessions() as session:
        idem = IdempotencyManager(session, c.settings.idempotency_window_minutes)
        if record_id is None:
            record_id = (await idem.create(task_name, args, celery_task_id, status="STARTED")).id
        else:
            await idem.set_status(record_id, "STARTED", celery_task_id=celery_task_id)
        try:
            result = await RUNNERS[task_name](c, **args)
        except Exception as exc:
            await idem.set_status(record_id, "FAILURE", {"error": f"{type(exc).__name__}: {exc}"})
            raise
        await idem.set_status(record_id, "SUCCESS", result)
        return {"task_execution_id": record_id, **result}
