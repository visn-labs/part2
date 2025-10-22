import math
import numpy as np
from typing import Iterable, List, Sequence, Tuple, TypedDict
from dataclasses import dataclass

@dataclass
class VectorEntry:
    id: str
    vector: List[float]

class VectorIndex:
    def __init__(self):
        self.entries: List[VectorEntry] = []

    def clear(self):
        self.entries.clear()

    def add(self, item_id: str, embedding: List[float]):
        self.entries.append(VectorEntry(item_id, embedding))

    def extend(self, items: Iterable[Tuple[str, Sequence[float]]]):
        for item_id, embedding in items:
            self.add(item_id, list(embedding))

    def _cosine(self, a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b:
            return 0.0
        va = np.array(a)
        vb = np.array(b)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0:
            return 0.0
        return float(np.dot(va, vb) / denom)

    class SearchResult(TypedDict):
        id: str
        score: float

    def search(self, query_vec: Sequence[float], top_k: int = 5) -> List[SearchResult]:
        scores = [(e.id, self._cosine(query_vec, e.vector)) for e in self.entries]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [{"id": str(i), "score": float(s)} for i, s in scores[:top_k]]

    def search_by_text(self, text: str, top_k: int = 5, *, dimension: int | None = None):
        if not self.entries and dimension is None:
            return []
        dim = dimension or (len(self.entries[0].vector) if self.entries else 16)
        pseudo = _hash_embedding(text, dim)
        return self.search(pseudo, top_k=top_k)


def _hash_embedding(text: str, dim: int) -> List[float]:
    if dim <= 0:
        return []
    buckets = [0.0] * dim
    if not text:
        return buckets
    for token in text.lower().split():
        slot = hash(token) % dim
        buckets[slot] += 1.0
    # Normalize vector length
    norm = np.linalg.norm(np.array(buckets))
    if norm == 0:
        return buckets
    return [float(val / norm) for val in buckets]
