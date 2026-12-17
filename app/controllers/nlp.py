"""Indexing, semantic search and answering (agent with tool calling, simple RAG, streaming)."""

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.container import Container
from ..core.metrics import ANSWERS, CHUNKS_INDEXED, LLM_COST, LLM_LATENCY, LLM_TOKENS, RETRIEVAL_LATENCY
from ..core.text import detect_language
from ..models.orm import Asset, Chunk, QueryLog
from ..stores.vectordb.base import SearchHit, VectorRecord
from .projects import ProjectController

log = logging.getLogger(__name__)

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the project's documents (Arabic and English) and return the most relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for: keywords or a full question."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "description": "How many passages (1-10)."},
            },
            "required": ["query"],
        },
    },
}
_CITATION = re.compile(r"\[S(\d+)\]")


@dataclass
class Source:
    label: str
    chunk_id: int
    asset_id: int | None
    filename: str
    page: int | None
    score: float
    snippet: str
    cited: bool = False


@dataclass
class Answer:
    answer: str
    mode: str
    language: str
    sources: list[Source]
    searches: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _snippet(text: str, n: int = 300) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def _source(label: str, hit: SearchHit) -> Source:
    m = hit.metadata
    return Source(label=label, chunk_id=hit.chunk_id, asset_id=m.get("asset_id"), filename=m.get("filename", "?"),
                  page=m.get("page"), score=round(hit.score, 5), snippet=_snippet(hit.text))


class NLPController:
    def __init__(self, c: Container):
        self.c = c
        self.projects = ProjectController(c)

    # ------------------------------------------------------------------ indexing
    async def index_push(self, session: AsyncSession, project_id: int, do_reset: bool = False, batch_size: int = 128) -> dict:
        collection = self.projects.collection(project_id)
        await self.c.vectordb.create_collection(collection, self.c.embedding.dim, reset=do_reset)
        if do_reset:
            await session.execute(update(Chunk).where(Chunk.project_id == project_id).values(indexed=False))
            await session.commit()

        inserted, touched_assets = 0, set()
        while True:
            rows = (await session.execute(
                select(Chunk, Asset.original_name).join(Asset, Asset.id == Chunk.asset_id)
                .where(Chunk.project_id == project_id, Chunk.indexed.is_(False))
                .order_by(Chunk.id).limit(batch_size))).all()
            if not rows:
                break
            vectors = await self.c.embedding.embed([ch.text for ch, _ in rows], kind="document")
            records = [VectorRecord(chunk_id=ch.id, vector=v, text=ch.text,
                                    metadata={"asset_id": ch.asset_id, "filename": fname, "page": ch.page, "chunk_order": ch.chunk_order})
                       for (ch, fname), v in zip(rows, vectors, strict=True)]
            inserted += await self.c.vectordb.insert(collection, records)
            ids = [ch.id for ch, _ in rows]
            touched_assets.update(ch.asset_id for ch, _ in rows)
            await session.execute(update(Chunk).where(Chunk.id.in_(ids)).values(indexed=True))
            await session.commit()
        if touched_assets:
            await session.execute(update(Asset).where(Asset.id.in_(touched_assets)).values(status="indexed"))
            await session.commit()
        CHUNKS_INDEXED.labels(self.c.vectordb.name).inc(inserted)
        return {"collection": collection, "inserted_vectors": inserted}

    async def index_info(self, project_id: int) -> dict:
        collection = self.projects.collection(project_id)
        return {"collection": collection, **await self.c.vectordb.collection_info(collection)}

    # ------------------------------------------------------------------ retrieval
    async def search(self, project_id: int, query: str, limit: int | None = None) -> list[SearchHit]:
        start = time.perf_counter()
        [vector] = await self.c.embedding.embed([query], kind="query")
        hits = await self.c.vectordb.search(self.projects.collection(project_id), vector, query, limit or self.c.settings.top_k)
        RETRIEVAL_LATENCY.labels(self.c.vectordb.name).observe(time.perf_counter() - start)
        return hits

    # ------------------------------------------------------------------ answering
    def _mode(self, requested: str | None) -> str:
        mode = (requested or self.c.settings.answer_mode).lower()
        gen = self.c.generation
        if gen is None:
            return "extractive"
        if mode == "agent" and not gen.supports_tools:
            return "simple"
        return mode if mode in ("agent", "simple", "extractive") else "agent"

    def _cost(self, prompt: int, completion: int) -> float:
        s = self.c.settings
        return round(prompt * s.price_input_per_mtok / 1e6 + completion * s.price_output_per_mtok / 1e6, 8)

    def _track_llm(self, seconds: float, prompt: int, completion: int) -> None:
        model = self.c.generation.model if self.c.generation else "none"
        LLM_LATENCY.labels(model).observe(seconds)
        LLM_TOKENS.labels(model, "prompt").inc(prompt)
        LLM_TOKENS.labels(model, "completion").inc(completion)
        LLM_COST.labels(model).inc(self._cost(prompt, completion))

    def _context_messages(self, tpl, question: str, sources: list[Source], hits: list[SearchHit]) -> list[dict]:
        docs = "\n\n".join(
            tpl.get("document", label=s.label, filename=s.filename, text=h.text,
                    page=tpl.get("page", page=s.page) if s.page else "")
            for s, h in zip(sources, hits, strict=True))
        return [{"role": "system", "content": tpl.get("simple_system")},
                {"role": "user", "content": f"{docs}\n\n{tpl.get('footer', question=question)}"}]

    async def answer(self, session: AsyncSession, project_id: int, question: str, top_k: int | None = None,
                     mode: str | None = None, channel: str = "api") -> Answer:
        start = time.perf_counter()
        question = question[: self.c.settings.input_max_characters]
        lang = detect_language(question)
        tpl = self.c.templates.for_language(lang)
        mode = self._mode(mode)
        project = await self.projects.get(session, project_id)

        if mode == "agent":
            result = await self._agent(project_id, project.name, question, top_k, tpl)
        else:
            hits = await self.search(project_id, question, top_k)
            sources = [_source(f"S{i + 1}", h) for i, h in enumerate(hits)]
            if not hits:
                result = Answer(tpl.get("not_found"), mode, lang, [], [question])
            elif mode == "extractive":
                for s in sources:
                    s.cited = True
                text = tpl.get("extractive_intro") + "\n\n" + "\n\n".join(f"[{s.label}] {s.snippet}" for s in sources)
                result = Answer(text, mode, lang, sources, [question])
            else:
                t0 = time.perf_counter()
                res = await self.c.generation.chat(self._context_messages(tpl, question, sources, hits))
                self._track_llm(time.perf_counter() - t0, res.prompt_tokens, res.completion_tokens)
                result = Answer((res.content or "").strip(), mode, lang, sources, [question],
                                res.prompt_tokens, res.completion_tokens)
                _mark_cited(result)

        result.language = lang
        result.cost_usd = self._cost(result.prompt_tokens, result.completion_tokens)
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        await self._log(session, project_id, question, result, channel)
        return result

    async def _agent(self, project_id: int, project_name: str, question: str, top_k: int | None, tpl) -> Answer:
        s = self.c.settings
        messages: list[dict] = [{"role": "system", "content": tpl.get("agent_system", project=project_name)},
                                {"role": "user", "content": question}]
        registry: dict[int, Source] = {}  # chunk_id -> Source; labels stay stable across searches
        searches: list[str] = []
        prompt_tok = completion_tok = 0
        text = ""
        for round_no in range(s.agent_max_tool_rounds + 1):
            if round_no == s.agent_max_tool_rounds:
                choice = "none"  # search budget used up: the model must answer now
            else:
                choice = "required" if round_no == 0 else "auto"
            t0 = time.perf_counter()
            res = await self.c.generation.chat(messages, tools=[SEARCH_TOOL], tool_choice=choice)
            self._track_llm(time.perf_counter() - t0, res.prompt_tokens, res.completion_tokens)
            prompt_tok += res.prompt_tokens
            completion_tok += res.completion_tokens
            if not res.tool_calls:
                text = res.content or ""
                break
            messages.append({"role": "assistant", "content": res.content, "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}} for tc in res.tool_calls]})
            for tc in res.tool_calls:
                content = await self._run_tool(project_id, tc.name, tc.arguments, registry, searches, top_k)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        sources = sorted(registry.values(), key=lambda x: int(x.label[1:]))
        result = Answer(text.strip(), "agent", "", sources, searches, prompt_tok, completion_tok)
        _mark_cited(result)
        return result

    async def _run_tool(self, project_id, name, raw_args, registry, searches, top_k) -> str:
        if name != "search_docs":
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            args = json.loads(raw_args or "{}")
            query = str(args["query"])
            k = max(1, min(int(args.get("top_k") or top_k or self.c.settings.top_k), 10))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return json.dumps({"error": "arguments must be JSON with a 'query' string"})
        searches.append(query)
        passages = []
        for hit in await self.search(project_id, query, k):
            src = registry.get(hit.chunk_id)
            if src is None:
                src = _source(f"S{len(registry) + 1}", hit)
                registry[hit.chunk_id] = src
            passages.append({"label": src.label, "file": src.filename, "page": src.page, "text": hit.text})
        return json.dumps({"results": passages} if passages else {"results": [], "note": "no matching passages"}, ensure_ascii=False)

    async def stream_answer(self, session: AsyncSession, project_id: int, question: str, top_k: int | None = None,
                            channel: str = "stream") -> AsyncIterator[dict]:
        """Retrieve, send the sources first, then stream the answer tokens. Yields SSE-ready event dicts."""
        start = time.perf_counter()
        question = question[: self.c.settings.input_max_characters]
        lang = detect_language(question)
        tpl = self.c.templates.for_language(lang)
        await self.projects.get(session, project_id)
        hits = await self.search(project_id, question, top_k)
        sources = [_source(f"S{i + 1}", h) for i, h in enumerate(hits)]
        yield {"event": "sources", "data": [asdict(s) for s in sources]}

        mode = "extractive" if self.c.generation is None else "simple"
        text, prompt, completion = "", 0, 0
        if not hits:
            text = tpl.get("not_found")
            yield {"event": "token", "data": text}
        elif mode == "extractive":
            text = tpl.get("extractive_intro") + "\n\n" + "\n\n".join(f"[{s.label}] {s.snippet}" for s in sources)
            yield {"event": "token", "data": text}
        else:
            t0 = time.perf_counter()
            async for chunk in self.c.generation.stream(self._context_messages(tpl, question, sources, hits)):
                if chunk.done:
                    prompt, completion = chunk.prompt_tokens, chunk.completion_tokens
                elif chunk.delta:
                    text += chunk.delta
                    yield {"event": "token", "data": chunk.delta}
            self._track_llm(time.perf_counter() - t0, prompt, completion)

        result = Answer(text.strip(), mode, lang, sources, [question], prompt, completion,
                        self._cost(prompt, completion), int((time.perf_counter() - start) * 1000))
        if mode == "simple":
            _mark_cited(result)
        await self._log(session, project_id, question, result, channel)
        yield {"event": "done", "data": {"mode": mode, "language": lang, "cited": [s.label for s in result.sources if s.cited],
                                         "prompt_tokens": prompt, "completion_tokens": completion,
                                         "cost_usd": result.cost_usd, "latency_ms": result.latency_ms}}

    async def _log(self, session: AsyncSession, project_id: int, question: str, r: Answer, channel: str) -> None:
        ANSWERS.labels(r.mode, channel, "yes" if r.sources else "no").inc()
        session.add(QueryLog(project_id=project_id, channel=channel, question=question, language=r.language, mode=r.mode,
                             num_sources=len(r.sources), prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                             cost_usd=r.cost_usd, latency_ms=r.latency_ms))
        await session.commit()


def _mark_cited(result: Answer) -> None:
    cited = {int(n) for n in _CITATION.findall(result.answer)}
    for s in result.sources:
        s.cited = int(s.label[1:]) in cited
