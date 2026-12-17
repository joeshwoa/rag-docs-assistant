"""Celery app: RabbitMQ broker, Redis results, three queues and a beat schedule.

Run a worker:  celery -A app.worker.celery_app worker -Q default,file_processing,data_indexing -l info
Run beat:      celery -A app.worker.celery_app beat -l info
Run Flower:    celery -A app.worker.celery_app flower --port=5555
"""

from celery import Celery

from ..core.config import get_settings

s = get_settings()

celery_app = Celery("rag_docs_assistant", broker=s.celery_broker_url or "memory://",
                    backend=s.celery_result_backend or "cache+memory://", include=["app.worker.tasks"])

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,  # a crashed worker's job goes back to the queue
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # long jobs: don't let one worker hoard messages
    task_time_limit=s.celery_task_time_limit,
    worker_concurrency=s.celery_worker_concurrency,
    result_expires=3600,
    task_default_queue="default",
    task_routes={
        "tasks.process_files": {"queue": "file_processing"},
        "tasks.process_and_index": {"queue": "file_processing"},
        "tasks.index_project": {"queue": "data_indexing"},
        "tasks.cleanup_task_records": {"queue": "default"},
    },
    beat_schedule={
        "cleanup-task-records-hourly": {"task": "tasks.cleanup_task_records", "schedule": 3600.0},
    },
    timezone="UTC",
)
