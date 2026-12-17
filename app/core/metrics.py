"""Prometheus metrics: HTTP traffic plus RAG-specific numbers (tokens, cost, retrieval and LLM latency)."""

import os
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest, multiprocess
from starlette.middleware.base import BaseHTTPMiddleware

HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "route"])

LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens used", ["model", "kind"])  # kind: prompt | completion
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated LLM cost in USD", ["model"])
LLM_LATENCY = Histogram("rag_llm_request_seconds", "LLM call latency", ["model"], buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32))
RETRIEVAL_LATENCY = Histogram("rag_retrieval_seconds", "Embedding + vector search latency", ["backend"],
                              buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2))
ANSWERS = Counter("rag_answers_total", "Questions answered", ["mode", "channel", "found"])
CHUNKS_INDEXED = Counter("rag_chunks_indexed_total", "Chunks pushed to the vector DB", ["backend"])
FILES_UPLOADED = Counter("rag_files_uploaded_total", "Files uploaded", ["extension"])


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        # Label by route template (/projects/{project_id}) so ids don't explode cardinality.
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"
        HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
        HTTP_REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        return response


def setup_metrics(app: FastAPI, path: str = "/metrics") -> None:
    app.add_middleware(PrometheusMiddleware)

    @app.get(path, include_in_schema=False)
    def metrics() -> Response:
        # With several uvicorn workers each process keeps its own counters; in multiprocess mode
        # (PROMETHEUS_MULTIPROC_DIR set) they are merged so one scrape sees the whole API.
        if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
            registry = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry)
            return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
