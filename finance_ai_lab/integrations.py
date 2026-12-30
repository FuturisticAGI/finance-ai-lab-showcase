"""Optional local Qdrant adapter; no network or API key at runtime."""
from .retrieval import HashEmbedder, Chunk, Hit, chunk_documents

class QdrantIndex:
    def __init__(self, chunks: list[Chunk] | None = None):
        from qdrant_client import QdrantClient, models
        self.chunks = chunk_documents() if chunks is None else list(chunks)
        self.embedder = HashEmbedder()
        self.client = QdrantClient(":memory:")
        self.name = "synthetic_finance"
        self.client.create_collection(self.name, vectors_config=models.VectorParams(
            size=self.embedder.dimensions, distance=models.Distance.COSINE))
        if self.chunks:
            self.client.upsert(self.name, [
                models.PointStruct(id=i, vector=self.embedder.embed(c.text),
                    payload={"chunk_id": c.id, "source": c.source, "text": c.text})
                for i, c in enumerate(self.chunks)
            ])

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be positive")
        points = self.client.query_points(self.name, query=self.embedder.embed(query), limit=k, with_payload=True).points
        return [Hit(Chunk(p.payload["chunk_id"], p.payload["source"], p.payload["text"]), float(p.score))
                for p in points]
