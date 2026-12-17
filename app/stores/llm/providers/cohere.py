"""Cohere (v2 REST API) for multilingual embeddings and chat. Plain httpx, no SDK needed."""

import json
from collections.abc import AsyncIterator

import httpx

from ..base import ChatResult, EmbeddingProvider, GenerationProvider, StreamChunk


class _CohereClient:
    def __init__(self, base_url: str, api_key: str, transport: httpx.AsyncBaseTransport | None = None):
        if not api_key:
            raise ValueError("COHERE_API_KEY is required for the cohere backend")
        self.http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=60,
            transport=transport,
        )


class CohereGeneration(GenerationProvider):
    """Chat without tool calling (use answer_mode=simple with this backend)."""

    name = "cohere"
    supports_tools = False

    def __init__(self, base_url, api_key, model, temperature, max_tokens, transport=None):
        self.c = _CohereClient(base_url, api_key, transport)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def _body(self, messages, stream=False):
        return {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "stream": stream}

    async def chat(self, messages, tools=None, tool_choice=None) -> ChatResult:
        r = await self.c.http.post("/v2/chat", json=self._body(messages))
        r.raise_for_status()
        data = r.json()
        text = "".join(p.get("text", "") for p in data["message"].get("content", []) if p.get("type") == "text")
        tokens = data.get("usage", {}).get("tokens", {})
        return ChatResult(content=text, prompt_tokens=int(tokens.get("input_tokens", 0)),
                          completion_tokens=int(tokens.get("output_tokens", 0)))

    async def stream(self, messages) -> AsyncIterator[StreamChunk]:
        prompt = completion = 0
        async with self.c.http.stream("POST", "/v2/chat", json=self._body(messages, stream=True)) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                if event.get("type") == "content-delta":
                    yield StreamChunk(delta=event["delta"]["message"]["content"]["text"])
                elif event.get("type") == "message-end":
                    tokens = event.get("delta", {}).get("usage", {}).get("tokens", {})
                    prompt, completion = int(tokens.get("input_tokens", 0)), int(tokens.get("output_tokens", 0))
        yield StreamChunk(done=True, prompt_tokens=prompt, completion_tokens=completion)


class CohereEmbedding(EmbeddingProvider):
    name = "cohere"

    def __init__(self, base_url, api_key, model, dim, transport=None):
        self.c = _CohereClient(base_url, api_key, transport)
        self.model, self.dim = model, dim

    async def embed(self, texts, kind="document"):
        input_type = "search_query" if kind == "query" else "search_document"
        out: list[list[float]] = []
        for start in range(0, len(texts), 96):  # Cohere's per-request limit
            r = await self.c.http.post("/v2/embed", json={"model": self.model, "texts": texts[start : start + 96],
                                                           "input_type": input_type, "embedding_types": ["float"]})
            r.raise_for_status()
            out.extend(r.json()["embeddings"]["float"])
        if out and len(out[0]) != self.dim:
            raise ValueError(f"{self.model} returned {len(out[0])}-dim vectors but EMBEDDING_DIM={self.dim}")
        return out
