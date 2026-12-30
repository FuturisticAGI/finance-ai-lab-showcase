"""Deterministic embeddings and cosine search with source lineage."""
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol
from .data import DOCUMENTS, Document

STOP = set("a an the and or to of is are be in on for from with what which who how when does do must before used use applies by".split())

@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def chunk_documents(documents: tuple[Document, ...] = DOCUMENTS) -> list[Chunk]:
    """Sentence-aware chunks with stable IDs and no cross-document mixing."""
    chunks = []
    for doc in documents:
        for i, sentence in enumerate(re.split(r"(?<=[.!?])\s+", doc.text.strip()), 1):
            if sentence:
                chunks.append(Chunk(f"{doc.id}:{i}", doc.id, sentence))
    return chunks

class HashEmbedder:
    """Stable sparse lexical hashing, not semantic neural embeddings."""
    def __init__(self, dimensions: int = 512):
        if dimensions < 32:
            raise ValueError("Use at least 32 dimensions")
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for token, count in Counter(tokenize(text)).items():
            idx = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big") % self.dimensions
            vec[idx] += count
        norm = math.sqrt(sum(x*x for x in vec))
        return [x / norm for x in vec] if norm else vec

def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions differ")
    return sum(x*y for x,y in zip(a,b))

class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Hit]: ...

class MemoryIndex:
    def __init__(self, chunks: list[Chunk] | None = None, embedder: HashEmbedder | None = None):
        self.chunks = chunk_documents() if chunks is None else list(chunks)
        self.embedder = embedder or HashEmbedder()
        self.vectors = [self.embedder.embed(c.text) for c in self.chunks]

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be positive")
        q = self.embedder.embed(query)
        scored = [Hit(c, cosine(q,v)) for c,v in zip(self.chunks,self.vectors)]
        return sorted(scored, key=lambda h: (-h.score,h.chunk.id))[:k]
