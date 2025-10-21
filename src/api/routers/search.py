from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import List
from ..dependencies import get_vector_index, get_metadata_store

router = APIRouter()

class SemanticSearchRequest(BaseModel):
    video_id: str = Field(..., description="Video ID scope")
    query: str = Field(..., description="Natural language query")
    top_k: int = Field(5, ge=1, le=50)

class SemanticSearchResult(BaseModel):
    id: str
    score: float
    description: str | None = None

class SemanticSearchResponse(BaseModel):
    query: str
    results: List[SemanticSearchResult]

@router.post("/", response_model=SemanticSearchResponse)
async def semantic_search(req: SemanticSearchRequest):
    index = get_vector_index(req.video_id)
    store = get_metadata_store()
    raw = index.search_by_text(req.query, top_k=req.top_k)
    enriched = []
    video_bucket = store.get(req.video_id, {})
    for r in raw:
        frame_id = r['id']
        meta = video_bucket.get(frame_id) or {}
        data = meta.get('data') or {}
        desc = data.get('description') or data.get('caption')
        enriched.append(SemanticSearchResult(id=frame_id, score=r['score'], description=desc))
    return SemanticSearchResponse(query=req.query, results=enriched)