"""Vector DB interface: one collection per project (and embedding size)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class VectorRecord:
    chunk_id: int
    vector: list[float]
    text: str
    metadata: dict = field(default_factory=dict)  # asset_id, filename, page, chunk_order


@dataclass
class SearchHit:
    chunk_id: int
    text: str
    score: float
    metadata: dict


class VectorDB(ABC):
    name: str
    supports_hybrid: bool = False

    async def connect(self) -> None:  # noqa: B027 - optional hook
        pass

    async def close(self) -> None:  # noqa: B027 - optional hook
        pass

    @abstractmethod
    async def collection_exists(self, collection: str) -> bool: ...

    @abstractmethod
    async def create_collection(self, collection: str, dim: int, reset: bool = False) -> bool: ...

    @abstractmethod
    async def delete_collection(self, collection: str) -> None: ...

    @abstractmethod
    async def collection_info(self, collection: str) -> dict: ...

    @abstractmethod
    async def insert(self, collection: str, records: list[VectorRecord]) -> int: ...

    @abstractmethod
    async def delete_by_asset(self, collection: str, asset_id: int) -> None: ...

    @abstractmethod
    async def search(self, collection: str, vector: list[float], query_text: str, limit: int) -> list[SearchHit]: ...


def collection_name(project_id: int, dim: int) -> str:
    return f"collection_{dim}_{project_id}"
