"""Provider interfaces for generation (chat) and embeddings."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, as returned by the model


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class StreamChunk:
    """A text delta, or (when `done`) the final usage numbers."""

    delta: str = ""
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class GenerationProvider(ABC):
    name: str
    model: str
    supports_tools: bool = False

    @abstractmethod
    async def chat(self, messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None) -> ChatResult: ...

    @abstractmethod
    def stream(self, messages: list[dict]) -> AsyncIterator[StreamChunk]: ...


class EmbeddingProvider(ABC):
    name: str
    model: str
    dim: int

    @abstractmethod
    async def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        """kind is "document" for indexing and "query" for search (some models embed them differently)."""
