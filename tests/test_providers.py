import json
from types import SimpleNamespace as NS

import httpx
import pytest

from app.core.config import Settings
from app.stores.llm.factory import LLMProviderFactory
from app.stores.llm.providers.cohere import CohereEmbedding, CohereGeneration
from app.stores.llm.providers.local import HashingEmbedding
from app.stores.llm.providers.openai_compat import OpenAIGeneration


async def test_openai_generation_parses_tool_calls_and_usage():
    async def create(**kw):
        create.kw = kw
        tc = NS(id="c1", function=NS(name="search_docs", arguments='{"query":"x"}'))
        return NS(choices=[NS(message=NS(content=None, tool_calls=[tc]))], usage=NS(prompt_tokens=11, completion_tokens=3))

    client = NS(chat=NS(completions=NS(create=create)))
    gen = OpenAIGeneration("", "k", "m", 0.1, 100, client=client)
    res = await gen.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}], tool_choice="required")
    assert res.tool_calls[0].name == "search_docs" and res.prompt_tokens == 11
    assert create.kw["tool_choice"] == "required"


def _cohere_transport(seen):
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/v2/embed":
            return httpx.Response(200, json={"embeddings": {"float": [[0.1, 0.2, 0.3] for _ in body["texts"]]}})
        if body.get("stream"):
            lines = [
                {"type": "content-delta", "delta": {"message": {"content": {"text": "مرحبا "}}}},
                {"type": "content-delta", "delta": {"message": {"content": {"text": "[S1]"}}}},
                {"type": "message-end", "delta": {"usage": {"tokens": {"input_tokens": 9, "output_tokens": 2}}}},
            ]
            return httpx.Response(200, text="".join(f"data: {json.dumps(x)}\n\n" for x in lines))
        return httpx.Response(200, json={"message": {"content": [{"type": "text", "text": "answer [S1]"}]},
                                         "usage": {"tokens": {"input_tokens": 20, "output_tokens": 4}}})
    return httpx.MockTransport(handler)


async def test_cohere_embed_uses_input_type():
    seen = []
    emb = CohereEmbedding("https://api.cohere.com", "key", "embed-multilingual-light-v3.0", 3, transport=_cohere_transport(seen))
    vecs = await emb.embed(["a", "b"], kind="query")
    assert len(vecs) == 2 and seen[0][1]["input_type"] == "search_query"


async def test_cohere_chat_and_stream():
    seen = []
    gen = CohereGeneration("https://api.cohere.com", "key", "command-r", 0.1, 100, transport=_cohere_transport(seen))
    res = await gen.chat([{"role": "user", "content": "q"}])
    assert res.content == "answer [S1]" and res.prompt_tokens == 20
    chunks = [c async for c in gen.stream([{"role": "user", "content": "q"}])]
    assert "".join(c.delta for c in chunks) == "مرحبا [S1]" and chunks[-1].done and chunks[-1].completion_tokens == 2


async def test_hash_embedding_is_normalized_and_lexical():
    a, b, c = await HashingEmbedding(256).embed(["annual leave days", "how many annual leave days", "شحن مجاني"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))  # noqa: E731
    assert abs(dot(a, a) - 1) < 1e-5 and dot(a, b) > dot(a, c)


def test_factory_without_key_means_extractive_mode():
    assert LLMProviderFactory(Settings(generation_backend="openai", generation_api_key="")).generation() is None
    ollama = LLMProviderFactory(Settings(generation_backend="openai", generation_base_url="http://ollama:11434/v1", generation_api_key="")).generation()
    assert ollama is not None and ollama.supports_tools
    with pytest.raises(ValueError):
        LLMProviderFactory(Settings(generation_backend="none", embedding_backend="nope")).embedding()
