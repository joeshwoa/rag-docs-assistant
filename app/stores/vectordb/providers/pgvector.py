"""pgvector: vectors in PostgreSQL next to the metadata, with optional hybrid (vector + full-text) search."""

import json
import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ....core.text import normalize_arabic
from ..base import SearchHit, VectorDB

RRF_K = 60  # Reciprocal Rank Fusion constant
_SAFE = re.compile(r"^[a-z0-9_]+$")


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


class PGVectorDB(VectorDB):
    name = "pgvector"
    supports_hybrid = True

    def __init__(self, engine: AsyncEngine, distance: str = "cosine", index_threshold: int = 100, hybrid: bool = True):
        self.engine = engine
        self.op, self.ops_class, self.score_sql = {
            "cosine": ("<=>", "vector_cosine_ops", "1 - (embedding <=> CAST(:emb AS vector))"),
            "dot": ("<#>", "vector_ip_ops", "-(embedding <#> CAST(:emb AS vector))"),
        }[distance]
        self.index_threshold = index_threshold
        self.hybrid = hybrid

    @staticmethod
    def _table(collection: str) -> str:
        if not _SAFE.match(collection):
            raise ValueError(f"invalid collection name {collection!r}")
        return f"vec_{collection}"

    async def connect(self) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    async def collection_exists(self, collection):
        async with self.engine.connect() as conn:
            row = await conn.execute(text("SELECT to_regclass(:t)"), {"t": self._table(collection)})
            return row.scalar() is not None

    async def create_collection(self, collection, dim, reset=False):
        t = self._table(collection)
        async with self.engine.begin() as conn:
            if reset:
                await conn.execute(text(f"DROP TABLE IF EXISTS {t}"))
            await conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    chunk_id BIGINT PRIMARY KEY,
                    asset_id INT NOT NULL,
                    text TEXT NOT NULL,
                    search_text TEXT NOT NULL,
                    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED,
                    metadata JSONB NOT NULL DEFAULT '{{}}',
                    embedding VECTOR({dim}) NOT NULL
                )"""))
            await conn.execute(text(f"CREATE INDEX IF NOT EXISTS {t}_tsv ON {t} USING gin (tsv)"))
            await conn.execute(text(f"CREATE INDEX IF NOT EXISTS {t}_asset ON {t} (asset_id)"))
            row = await conn.execute(text(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = CAST(:t AS regclass) AND attname = 'embedding'"), {"t": t})
            existing = row.scalar()
            if existing != dim:
                raise RuntimeError(f"{t} stores {existing}-dim vectors, not {dim}. Re-index with do_reset=true.")
        return True

    async def delete_collection(self, collection):
        async with self.engine.begin() as conn:
            await conn.execute(text(f"DROP TABLE IF EXISTS {self._table(collection)}"))

    async def collection_info(self, collection):
        t = self._table(collection)
        if not await self.collection_exists(collection):
            return {"exists": False}
        async with self.engine.connect() as conn:
            count = (await conn.execute(text(f"SELECT count(*) FROM {t}"))).scalar()
            idx = (await conn.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = :t AND indexname = :i"),
                                      {"t": t, "i": f"{t}_hnsw"})).scalar()
            size = (await conn.execute(text("SELECT pg_size_pretty(pg_total_relation_size(CAST(:t AS regclass)))"), {"t": t})).scalar()
        return {"exists": True, "backend": self.name, "vectors": count, "hnsw_index": bool(idx), "size": size}

    async def insert(self, collection, records):
        if not records:
            return 0
        t = self._table(collection)
        rows = [
            {"cid": r.chunk_id, "aid": int(r.metadata.get("asset_id", 0)), "text": r.text,
             "st": normalize_arabic(r.text.lower()), "meta": json.dumps(r.metadata, ensure_ascii=False), "emb": _vec(r.vector)}
            for r in records
        ]
        async with self.engine.begin() as conn:
            await conn.execute(text(f"""
                INSERT INTO {t} (chunk_id, asset_id, text, search_text, metadata, embedding)
                VALUES (:cid, :aid, :text, :st, CAST(:meta AS jsonb), CAST(:emb AS vector))
                ON CONFLICT (chunk_id) DO UPDATE SET text = EXCLUDED.text, search_text = EXCLUDED.search_text,
                    metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"""), rows)
            count = (await conn.execute(text(f"SELECT count(*) FROM {t}"))).scalar()
            if count >= self.index_threshold:
                # Below the threshold an exact scan is faster and perfectly accurate.
                await conn.execute(text(
                    f"CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw (embedding {self.ops_class})"))
        return len(rows)

    async def delete_by_asset(self, collection, asset_id):
        if await self.collection_exists(collection):
            async with self.engine.begin() as conn:
                await conn.execute(text(f"DELETE FROM {self._table(collection)} WHERE asset_id = :a"), {"a": asset_id})

    async def search(self, collection, vector, query_text, limit):
        if not await self.collection_exists(collection):
            return []
        t, op = self._table(collection), self.op
        n = max(limit * 4, 20)
        params = {"emb": _vec(vector), "n": n, "limit": limit, "k": RRF_K}
        if not (self.hybrid and query_text.strip()):
            sql = f"""SELECT chunk_id, text, metadata, {self.score_sql} AS score
                      FROM {t} ORDER BY embedding {op} CAST(:emb AS vector) LIMIT :limit"""
        else:
            kw = normalize_arabic(query_text.lower())
            words = [w for w in re.findall(r"\w+", kw, re.UNICODE) if len(w) > 2]
            params.update(kw=kw, kw_or=" | ".join(dict.fromkeys(words)))
            # Vector ranks fused with two full-text rankings (all words, any word) via RRF.
            sql = f"""
                WITH vec AS (
                    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY embedding {op} CAST(:emb AS vector)) AS rnk
                    FROM {t} ORDER BY embedding {op} CAST(:emb AS vector) LIMIT :n),
                kw AS (
                    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rnk
                    FROM {t}, plainto_tsquery('simple', :kw) q WHERE tsv @@ q
                    ORDER BY ts_rank_cd(tsv, q) DESC LIMIT :n),
                kw_or AS (
                    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rnk
                    FROM {t}, to_tsquery('simple', :kw_or) q WHERE :kw_or <> '' AND tsv @@ q
                    ORDER BY ts_rank_cd(tsv, q) DESC LIMIT :n),
                fused AS (
                    SELECT chunk_id, SUM(1.0 / (:k + rnk)) AS score
                    FROM (SELECT * FROM vec UNION ALL SELECT * FROM kw UNION ALL SELECT * FROM kw_or) r
                    GROUP BY chunk_id)
                SELECT v.chunk_id, v.text, v.metadata, f.score
                FROM fused f JOIN {t} v USING (chunk_id) ORDER BY f.score DESC LIMIT :limit"""
        async with self.engine.connect() as conn:
            rows = (await conn.execute(text(sql), params)).mappings().all()
        return [SearchHit(chunk_id=r["chunk_id"], text=r["text"], score=float(r["score"]), metadata=dict(r["metadata"])) for r in rows]
