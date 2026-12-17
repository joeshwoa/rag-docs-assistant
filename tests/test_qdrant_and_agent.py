"""Qdrant provider (embedded, in memory) and the agent loop on top of it, with no Postgres."""

import json

import pytest
from qdrant_client import AsyncQdrantClient

from app.controllers.nlp import NLPController
from app.core.config import Settings
from app.core.container import Container
from app.stores.llm.base import ChatResult, ToolCall
from app.stores.llm.providers.local import HashingEmbedding
from app.stores.vectordb.base import VectorRecord, collection_name
from app.stores.vectordb.providers.qdrant import QdrantDB
from app.templates.parser import TemplateParser
from tests.fakes import ScriptedLLM

DOCS = [
    (1, 10, "leave_policy.md", "Full-time employees get 21 working days of paid annual leave per year."),
    (2, 10, "leave_policy.md", "Employees can work remotely up to 2 days per week after probation."),
    (3, 20, "return_policy_ar.md", "يحق للعميل استرجاع المنتج خلال ١٤ يومًا من تاريخ الاستلام."),
]


@pytest.fixture
async def qdrant_container():
    emb = HashingEmbedding(128)
    db = QdrantDB(client=AsyncQdrantClient(location=":memory:"))
    col = collection_name(1, emb.dim)
    await db.create_collection(col, emb.dim)
    vectors = await emb.embed([d[3] for d in DOCS])
    await db.insert(col, [VectorRecord(cid, v, text, {"asset_id": aid, "filename": fn, "page": None})
                          for (cid, aid, fn, text), v in zip(DOCS, vectors)])
    c = Container(settings=Settings(embedding_dim=128), engine=None, sessions=None, generation=None,
                  embedding=emb, vectordb=db, templates=TemplateParser("ar", "en"))
    yield c, col
    await db.close()


async def test_qdrant_crud(qdrant_container):
    c, col = qdrant_container
    info = await c.vectordb.collection_info(col)
    assert info["vectors"] == 3
    [q] = await c.embedding.embed(["annual leave days"], kind="query")
    hits = await c.vectordb.search(col, q, "annual leave days", 2)
    assert hits[0].chunk_id == 1 and hits[0].metadata["filename"] == "leave_policy.md"
    await c.vectordb.delete_by_asset(col, 10)
    assert (await c.vectordb.collection_info(col))["vectors"] == 1
    await c.vectordb.create_collection(col, 128, reset=True)
    assert (await c.vectordb.collection_info(col))["vectors"] == 0


async def test_agent_searches_then_cites(qdrant_container):
    c, _ = qdrant_container
    c.generation = ScriptedLLM([
        ChatResult(None, [ToolCall("c1", "search_docs", json.dumps({"query": "annual leave days"}))]),
        ChatResult(None, [ToolCall("c2", "search_docs", json.dumps({"query": "إجازة سنوية", "top_k": 2}))]),
        ChatResult("Full-time staff get 21 days [S1].", [], 200, 12),
    ])
    nlp = NLPController(c)
    result = await nlp._agent(1, "HR", "How many leave days?", None, c.templates.for_language("en"))
    assert result.searches == ["annual leave days", "إجازة سنوية"]
    labels = {s.label: s for s in result.sources}
    assert labels["S1"].filename == "leave_policy.md" and labels["S1"].cited
    assert len(labels) == len({s.chunk_id for s in result.sources})  # no duplicate labels across searches
    reqs = c.generation.requests
    assert [r["tool_choice"] for r in reqs] == ["required", "auto", "auto"]
    tool_msg = reqs[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["results"][0]["label"] == "S1"


async def test_agent_search_budget_forces_answer(qdrant_container):
    c, _ = qdrant_container
    c.settings = Settings(embedding_dim=128, agent_max_tool_rounds=1)
    c.generation = ScriptedLLM([ChatResult(None, [ToolCall("c1", "search_docs", '{"query":"x"}')]),
                                ChatResult("I could not find it in the documents.")])
    await NLPController(c)._agent(1, "HR", "unknown?", None, c.templates)
    assert c.generation.requests[-1]["tool_choice"] == "none"


async def test_agent_reports_bad_tool_arguments(qdrant_container):
    c, _ = qdrant_container
    c.generation = ScriptedLLM([ChatResult(None, [ToolCall("c1", "search_docs", "not json")]), ChatResult("Sorry.")])
    await NLPController(c)._agent(1, "HR", "q", None, c.templates)
    assert "error" in json.loads(c.generation.requests[1]["messages"][-1]["content"])


def test_mode_falls_back_without_tools():
    c = Container(settings=Settings(answer_mode="agent"), engine=None, sessions=None, generation=None,
                  embedding=HashingEmbedding(8), vectordb=None, templates=TemplateParser())
    assert NLPController(c)._mode(None) == "extractive"
    c.generation = ScriptedLLM()
    c.generation.supports_tools = False
    assert NLPController(c)._mode(None) == "simple"
