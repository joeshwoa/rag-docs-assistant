"""OpenAI-compatible provider: OpenAI, OpenRouter, Ollama (/v1), vLLM, Groq, Together, LM Studio..."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from ..base import ChatResult, EmbeddingProvider, GenerationProvider, StreamChunk, ToolCall


class OpenAIGeneration(GenerationProvider):
    name = "openai"
    supports_tools = True

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float, max_tokens: int, client=None):
        # Ollama ignores the key but the SDK requires a non-empty one.
        self.client = client or AsyncOpenAI(base_url=base_url or None, api_key=api_key or "not-needed")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def chat(self, messages, tools=None, tool_choice=None) -> ChatResult:
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens)
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice or "auto")
        resp = await self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}") for tc in (msg.tool_calls or [])]
        usage = getattr(resp, "usage", None)
        return ChatResult(
            content=msg.content,
            tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    async def stream(self, messages) -> AsyncIterator[StreamChunk]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        prompt = completion = 0
        async for event in stream:
            if getattr(event, "usage", None):
                prompt = event.usage.prompt_tokens or 0
                completion = event.usage.completion_tokens or 0
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                yield StreamChunk(delta=event.choices[0].delta.content)
        yield StreamChunk(done=True, prompt_tokens=prompt, completion_tokens=completion)


class OpenAIEmbedding(EmbeddingProvider):
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, dim: int, client=None):
        self.client = client or AsyncOpenAI(base_url=base_url or None, api_key=api_key or "not-needed")
        self.model = model
        self.dim = dim

    async def embed(self, texts, kind="document"):
        out: list[list[float]] = []
        for start in range(0, len(texts), 64):
            resp = await self.client.embeddings.create(model=self.model, input=texts[start : start + 64])
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        if out and len(out[0]) != self.dim:
            raise ValueError(f"{self.model} returned {len(out[0])}-dim vectors but EMBEDDING_DIM={self.dim}")
        return out
