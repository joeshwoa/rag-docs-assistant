"""Qdrant: dedicated vector database (server via QDRANT_URL, or embedded local storage)."""

from qdrant_client import AsyncQdrantClient, models

from ..base import SearchHit, VectorDB


class QdrantDB(VectorDB):
    name = "qdrant"
    supports_hybrid = False

    def __init__(self, url: str = "", path: str = "data/qdrant", distance: str = "cosine", client: AsyncQdrantClient | None = None):
        self.client = client or (AsyncQdrantClient(url=url) if url else AsyncQdrantClient(path=path))
        self.distance = {"cosine": models.Distance.COSINE, "dot": models.Distance.DOT}[distance]

    async def close(self):
        await self.client.close()

    async def collection_exists(self, collection):
        return await self.client.collection_exists(collection)

    async def create_collection(self, collection, dim, reset=False):
        if reset and await self.collection_exists(collection):
            await self.client.delete_collection(collection)
        if not await self.collection_exists(collection):
            await self.client.create_collection(collection, vectors_config=models.VectorParams(size=dim, distance=self.distance))
            await self.client.create_payload_index(collection, "asset_id", models.PayloadSchemaType.INTEGER)
        return True

    async def delete_collection(self, collection):
        if await self.collection_exists(collection):
            await self.client.delete_collection(collection)

    async def collection_info(self, collection):
        if not await self.collection_exists(collection):
            return {"exists": False}
        info = await self.client.get_collection(collection)
        count = await self.client.count(collection, exact=True)
        return {"exists": True, "backend": self.name, "vectors": count.count, "status": str(info.status)}

    async def insert(self, collection, records):
        if not records:
            return 0
        points = [models.PointStruct(id=r.chunk_id, vector=r.vector, payload={"text": r.text, **r.metadata}) for r in records]
        for start in range(0, len(points), 256):
            await self.client.upsert(collection, points=points[start : start + 256])
        return len(points)

    async def delete_by_asset(self, collection, asset_id):
        if await self.collection_exists(collection):
            flt = models.Filter(must=[models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id))])
            await self.client.delete(collection, points_selector=models.FilterSelector(filter=flt))

    async def search(self, collection, vector, query_text, limit):
        if not await self.collection_exists(collection):
            return []
        res = await self.client.query_points(collection, query=vector, limit=limit, with_payload=True)
        hits = []
        for p in res.points:
            payload = dict(p.payload or {})
            text = payload.pop("text", "")
            hits.append(SearchHit(chunk_id=int(p.id), text=text, score=float(p.score), metadata=payload))
        return hits
