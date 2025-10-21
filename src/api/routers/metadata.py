from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any
from ..dependencies import get_metadata_store, get_vector_index

router = APIRouter()

class MetadataItem(BaseModel):
    video_id: str = Field(..., examples=["vid_001"], description="Video identifier")
    id: str = Field(..., examples=["kf_123"], description="Keyframe ID unique within video")
    embedding: List[float] = Field(..., description="Vector embedding", min_length=4)
    data: Dict[str, Any] = Field(default_factory=dict)

    @field_validator('embedding')
    @classmethod
    def validate_embedding(cls, v):  # type: ignore
        if any(not isinstance(x, (int, float)) for x in v):
            raise ValueError("Embedding must be numeric list")
        return [float(x) for x in v]

class MetadataQuery(BaseModel):
    video_id: str
    query: str
    top_k: int = Field(5, ge=1, le=50)

class IndexRequest(BaseModel):
    items: List[MetadataItem]

class IndexResponse(BaseModel):
    indexed: int

@router.post("/index", response_model=IndexResponse)
async def index_metadata(req: IndexRequest):
    store = get_metadata_store()
    # Index items per video
    for item in req.items:
        video_bucket = store.setdefault(item.video_id, {})
        video_bucket[item.id] = item.model_dump()
        v_index = get_vector_index(item.video_id)
        v_index.add(item.id, item.embedding)
    return IndexResponse(indexed=len(req.items))

@router.get("/{video_id}/{item_id}")
async def get_metadata(video_id: str, item_id: str):
    store = get_metadata_store()
    video_bucket = store.get(video_id)
    if not video_bucket or item_id not in video_bucket:
        raise HTTPException(status_code=404, detail="Metadata not found")
    return video_bucket[item_id]

@router.get("")
async def list_metadata(video_id: str, limit: int = 50, offset: int = 0):
    store = get_metadata_store()
    video_bucket = store.get(video_id, {})
    items = list(video_bucket.values())
    return {"video_id": video_id, "items": items[offset: offset + limit], "total": len(items)}

class SearchResultItem(BaseModel):
    id: str
    score: float

class SearchResponse(BaseModel):
    results: List[SearchResultItem]

@router.post("/search", response_model=SearchResponse)
async def semantic_search(q: MetadataQuery):
    index = get_vector_index(q.video_id)
    raw_results = index.search_by_text(q.query, top_k=q.top_k)
    items = [SearchResultItem(id=r['id'], score=r['score']) for r in raw_results]
    return SearchResponse(results=items)
