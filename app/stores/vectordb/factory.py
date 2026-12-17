"""Pick the vector DB from settings (the "vector DB factory")."""

from sqlalchemy.ext.asyncio import AsyncEngine

from ...core.config import Settings
from .base import VectorDB


class VectorDBProviderFactory:
    def __init__(self, settings: Settings, engine: AsyncEngine):
        self.s, self.engine = settings, engine

    def create(self) -> VectorDB:
        backend = self.s.vector_db_backend.lower()
        if backend == "pgvector":
            from .providers.pgvector import PGVectorDB

            return PGVectorDB(self.engine, self.s.vector_db_distance, self.s.pgvector_index_threshold, self.s.hybrid_search)
        if backend == "qdrant":
            from .providers.qdrant import QdrantDB

            return QdrantDB(self.s.qdrant_url, self.s.qdrant_path, self.s.vector_db_distance)
        raise ValueError(f"Unknown VECTOR_DB_BACKEND '{self.s.vector_db_backend}' (pgvector, qdrant)")
