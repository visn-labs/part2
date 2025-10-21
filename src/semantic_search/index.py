import math
import numpy as np
from typing import List, Dict, Tuple, TypedDict
from dataclasses import dataclass

@dataclass
class VectorEntry:
    id: str
    vector: List[float]

class VectorIndex:
    def __init__(self):
        self.entries: List[VectorEntry] = []

    def add(self, item_id: str, embedding: List[float]):
        self.entries.append(VectorEntry(item_id, embedding))

    def _cosine(self, a: List[float], b: List[float]) -> float:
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

    def search(self, query_vec: List[float], top_k: int = 5) -> List[SearchResult]:
        scores = [(e.id, self._cosine(query_vec, e.vector)) for e in self.entries]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [{"id": str(i), "score": float(s)} for i, s in scores[:top_k]]

    def search_by_text(self, text: str, top_k: int = 5):
        # Placeholder: simple hash-based pseudo-embedding
        pseudo = [ (hash(text) % 997) / 997.0 ] * 16
        return self.search(pseudo, top_k=top_k)
