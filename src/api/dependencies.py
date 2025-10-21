from functools import lru_cache
from typing import Dict, Any, DefaultDict
from collections import defaultdict
from ..storage.azure_client import AzureKeyframeStorage, BaseKeyframeStorage
from ..semantic_search.index import VectorIndex
from ..rag.pipeline import RagPipeline
from ..prompts import templates

# Simple in-memory metadata store (module-level)
_METADATA_STORE: Dict[str, Dict[str, Any]] = {}

def get_metadata_store() -> Dict[str, Dict[str, Any]]:
    return _METADATA_STORE

@lru_cache()
def get_storage() -> BaseKeyframeStorage:
    return AzureKeyframeStorage.from_env()

_VECTOR_INDEXES: Dict[str, VectorIndex] = {}

def get_vector_index(video_id: str | None = None) -> VectorIndex:
    """Return vector index. If video_id provided, return/create scoped index; else legacy global index."""
    if video_id is None:
        if '_global' not in _VECTOR_INDEXES:
            _VECTOR_INDEXES['_global'] = VectorIndex()
        return _VECTOR_INDEXES['_global']
    if video_id not in _VECTOR_INDEXES:
        _VECTOR_INDEXES[video_id] = VectorIndex()
    return _VECTOR_INDEXES[video_id]

@lru_cache()
def get_rag_pipeline() -> RagPipeline:
    return RagPipeline(storage=get_storage(), prompts=templates, metadata_store=get_metadata_store(), index=None)
