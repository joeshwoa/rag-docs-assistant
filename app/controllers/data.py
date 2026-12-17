"""Upload validation and storage, then file processing into chunks."""

import hashlib
import logging
import re
import uuid
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.container import Container
from ..core.loaders import load_file
from ..core.metrics import FILES_UPLOADED
from ..core.text import chunk_text, detect_language
from ..models.orm import Asset, Chunk
from .projects import ProjectController

log = logging.getLogger(__name__)


class UploadError(Exception):
    def __init__(self, signal: str, message: str, status: int = 400):
        super().__init__(message)
        self.signal, self.message, self.status = signal, message, status


def safe_filename(name: str) -> str:
    """Keep letters (any script), digits, dot, dash and underscore; never trust client paths."""
    name = Path(name or "file").name
    stem, dot, ext = name.rpartition(".")
    stem = re.sub(r"[^\w\-]+", "_", stem if dot else name, flags=re.UNICODE).strip("_") or "file"
    return f"{stem[:80]}.{ext.lower()}" if dot else stem[:80]


class DataController:
    def __init__(self, c: Container):
        self.c = c
        self.projects = ProjectController(c)

    def validate_meta(self, upload: UploadFile) -> str:
        ext = Path(upload.filename or "").suffix.lower()
        allowed = self.c.settings.file_allowed_extensions
        if ext not in allowed:
            raise UploadError("file_type_not_supported", f"'{ext or upload.filename}' is not allowed. Allowed: {', '.join(allowed)}", 415)
        return ext

    async def save_upload(self, session: AsyncSession, project_id: int, upload: UploadFile) -> tuple[Asset, bool]:
        """Stream the upload to disk in chunks, enforcing the size limit. Returns (asset, created)."""
        ext = self.validate_meta(upload)
        max_bytes = self.c.settings.file_max_size_mb * 1024 * 1024
        folder = self.projects.files_dir(project_id)
        stored = f"{uuid.uuid4().hex[:12]}_{safe_filename(upload.filename)}"
        path = folder / stored
        sha, size = hashlib.sha256(), 0
        try:
            with path.open("wb") as out:
                while block := await upload.read(self.c.settings.file_read_chunk_bytes):
                    size += len(block)
                    if size > max_bytes:
                        raise UploadError("file_size_exceeded", f"File is larger than {self.c.settings.file_max_size_mb} MB", 413)
                    sha.update(block)
                    out.write(block)
            if size == 0:
                raise UploadError("file_empty", "File is empty")
        except Exception:
            path.unlink(missing_ok=True)
            raise

        digest = sha.hexdigest()
        existing = await session.scalar(select(Asset).where(Asset.project_id == project_id, Asset.sha256 == digest))
        if existing:
            path.unlink(missing_ok=True)
            return existing, False
        asset = Asset(project_id=project_id, original_name=Path(upload.filename).name, stored_name=stored,
                      extension=ext, size_bytes=size, sha256=digest, status="uploaded")
        session.add(asset)
        await session.commit()
        await session.refresh(asset)
        FILES_UPLOADED.labels(ext).inc()
        return asset, True

    async def list_assets(self, session: AsyncSession, project_id: int) -> list[Asset]:
        return list((await session.scalars(select(Asset).where(Asset.project_id == project_id).order_by(Asset.id))).all())

    async def delete_asset(self, session: AsyncSession, project_id: int, asset_id: int) -> bool:
        asset = await session.get(Asset, asset_id)
        if asset is None or asset.project_id != project_id:
            return False
        await self.c.vectordb.delete_by_asset(self.projects.collection(project_id), asset_id)
        (self.projects.files_dir(project_id) / asset.stored_name).unlink(missing_ok=True)
        await session.delete(asset)
        await session.commit()
        return True

    async def process(self, session: AsyncSession, project_id: int, file_id: int | None = None,
                      chunk_size: int | None = None, overlap: int | None = None, do_reset: bool = False) -> dict:
        """Split files into chunks stored in Postgres. Already-processed files are skipped unless do_reset."""
        chunk_size = chunk_size or self.c.settings.chunk_size
        overlap = self.c.settings.chunk_overlap if overlap is None else overlap
        if overlap >= chunk_size:
            raise UploadError("bad_chunk_settings", "overlap must be smaller than chunk_size")

        query = select(Asset).where(Asset.project_id == project_id)
        if file_id is not None:
            query = query.where(Asset.id == file_id)
        assets = list((await session.scalars(query.order_by(Asset.id))).all())
        if file_id is not None and not assets:
            raise UploadError("file_not_found", f"No file {file_id} in project {project_id}", 404)

        if do_reset:
            collection = self.projects.collection(project_id)
            if file_id is None:
                await session.execute(delete(Chunk).where(Chunk.project_id == project_id))
                await self.c.vectordb.delete_collection(collection)
            else:
                await session.execute(delete(Chunk).where(Chunk.asset_id == file_id))
                await self.c.vectordb.delete_by_asset(collection, file_id)
            await session.execute(update(Asset).where(Asset.id.in_([a.id for a in assets])).values(status="uploaded", num_chunks=0))
            await session.commit()
            for a in assets:
                await session.refresh(a)

        result = {"processed_files": 0, "skipped_files": 0, "inserted_chunks": 0, "failed_files": []}
        folder = self.projects.files_dir(project_id)
        for asset in assets:
            if asset.num_chunks > 0 and asset.status in ("processed", "indexed"):
                result["skipped_files"] += 1
                continue
            try:
                pages = load_file(folder / asset.stored_name)
                rows = [(p.number, piece) for p in pages for piece in chunk_text(p.text, chunk_size, overlap)]
            except Exception as exc:  # corrupt PDF, missing file...
                log.exception("processing %s failed", asset.original_name)
                asset.status = "failed"
                result["failed_files"].append({"file_id": asset.id, "error": f"{type(exc).__name__}: {exc}"})
                await session.commit()
                continue
            session.add_all(Chunk(project_id=project_id, asset_id=asset.id, chunk_order=i, page=page, text=txt)
                            for i, (page, txt) in enumerate(rows))
            asset.num_chunks = len(rows)
            asset.status = "processed" if rows else "empty"
            asset.language = detect_language(" ".join(t for _, t in rows[:5])) if rows else None
            await session.commit()
            result["processed_files"] += 1
            result["inserted_chunks"] += len(rows)
        return result
