"""Celery tasks executed eagerly (no broker) against the test database."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from tests.conftest import SAMPLES


@pytest.fixture(scope="module")
def eager(test_db_url, tmp_path_factory):
    files_dir = str(tmp_path_factory.mktemp("celery-files"))
    mp = pytest.MonkeyPatch()  # workers read settings from the environment, like in production
    for k, v in dict(DATABASE_URL=test_db_url, EMBEDDING_BACKEND="hash", EMBEDDING_DIM="384",
                     GENERATION_BACKEND="none", FILES_DIR=files_dir).items():
        mp.setenv(k, v)
    from app.core.config import get_settings

    get_settings.cache_clear()
    from app.worker.celery_app import celery_app

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    yield Settings(database_url=test_db_url, embedding_backend="hash", embedding_dim=384, generation_backend="none", files_dir=files_dir)
    celery_app.conf.task_always_eager = False
    mp.undo()
    get_settings.cache_clear()


def test_workflow_task_records_execution(eager):
    from app.main import create_app
    from app.worker import tasks

    with TestClient(create_app(eager)) as c:
        c.post("/api/v1/data/upload/42", files=[("files", ("leave_policy.md", (SAMPLES / "leave_policy.md").read_bytes()))])
        out = tasks.process_and_index.apply(kwargs={"args": {"project_id": 42}}).get()
        assert out["processing"]["processed_files"] == 1 and out["indexing"]["inserted_vectors"] > 0
        rec = c.get(f"/api/v1/tasks/{out['task_execution_id']}").json()
        assert rec["status"] == "SUCCESS" and rec["task"] == "process_and_index"
        assert tasks.cleanup_task_records.apply().get() == {"deleted": 0}  # fresh records are kept
