from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    description: str | None
    created_at: datetime | None = None


class AssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    project_id: int
    original_name: str
    extension: str
    size_bytes: int
    language: str | None
    status: str
    num_chunks: int
    created_at: datetime | None = None


class UploadResult(BaseModel):
    filename: str
    signal: str  # file_uploaded | file_duplicate | file_type_not_supported | file_size_exceeded | file_empty
    file_id: int | None = None
    message: str | None = None


class ProcessRequest(BaseModel):
    file_id: int | None = None
    chunk_size: int | None = Field(None, ge=100, le=8000)
    overlap_size: int | None = Field(None, ge=0, le=2000)
    do_reset: bool = False
    background: bool | None = Field(None, description="Run on a Celery worker (default: yes when Celery is configured)")


class PushRequest(BaseModel):
    do_reset: bool = False
    background: bool | None = None


class SearchRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    limit: int = Field(5, ge=1, le=20)


class AnswerRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    limit: int | None = Field(None, ge=1, le=10)
    mode: str | None = Field(None, pattern="^(agent|simple|extractive)$")


class JobOut(BaseModel):
    task_execution_id: int
    status: str
    celery_task_id: str | None = None
    deduplicated: bool = False
    result: dict | None = None
