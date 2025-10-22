from __future__ import annotations

import math
import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..dependencies import (
    get_metadata_store,
    get_rag_pipeline,
    get_storage,
    get_vector_index,
)

async def _load_camera_metadata(camera_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    storage = get_storage()
    frames = await storage.get_camera_frames(camera_id)
    if not frames:
        frames = await storage.list_keyframes(camera_id)
    metadata_map = _build_metadata_map(frames)
    return frames, metadata_map

router = APIRouter()


SUMMARY_PROMPT = "Provide a concise summary of recent activity captured by the camera."
REASONING_SEARCH_LIMIT = 12


class CameraSummaryRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    camera_id: str = Field(..., alias="camId")


class CameraReasoningRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    camera_id: str = Field(..., alias="camId")
    user_query: str = Field(..., alias="userQuery", description="Question to answer using keyframe evidence")


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _normalize_frame_id(frame: Dict[str, Any]) -> Optional[str]:
    def _clean(raw: Any) -> Optional[str]:
        if raw is None:
            return None
        fid_str = str(raw).strip()
        if not fid_str:
            return None
        if any(ch.isalnum() for ch in fid_str):
            return fid_str
        return None

    fid = _clean(frame.get("id") or frame.get("frameId") or frame.get("frame_id"))
    if fid:
        return fid
    blob_name = frame.get("blobName") or frame.get("blob_name") or frame.get("path") or frame.get("blob")
    if blob_name:
        base = os.path.basename(str(blob_name).strip())
        root, _ext = os.path.splitext(base)
        root = root.strip()
        if root:
            return root
    return None


def _build_metadata_map(frames: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    metadata_map: Dict[str, Dict[str, Any]] = {}
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        fid = _normalize_frame_id(frame)
        if not fid:
            continue
        entry = dict(frame)
        entry["id"] = fid
        if "timestamp" not in entry:
            ts = _safe_float(frame.get("timestamp") or frame.get("time") or frame.get("ts"))
            if ts is not None:
                entry["timestamp"] = ts
        if "score" not in entry:
            score = _safe_float(frame.get("score") or frame.get("intensity"))
            if score is not None:
                entry["score"] = score
        metadata_map[fid] = entry
    return metadata_map


def _build_retrieval_records(frame_ids: List[str], metadata_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for fid in frame_ids:
        meta = metadata_map.get(fid, {})
        records.append(
            {
                "id": fid,
                "score": _safe_float(meta.get("score")),
                "timestamp": _safe_float(meta.get("timestamp")),
                "stage": meta.get("stage"),
            }
        )
    return records


def _build_scoring_summary(
    frame_ids: List[str],
    metadata_map: Dict[str, Dict[str, Any]],
    candidate_scores: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    candidate_lookup: Dict[str, Optional[float]] = {}
    if candidate_scores:
        for item in candidate_scores:
            if not isinstance(item, dict):
                continue
            fid = str(item.get("id")) if item.get("id") not in (None, "") else None
            if not fid:
                continue
            candidate_lookup[fid] = _safe_float(item.get("score"))
    frame_breakdown: List[Dict[str, Any]] = []
    scores: List[float] = []
    for fid in frame_ids:
        meta = metadata_map.get(fid, {})
        meta_score = _safe_float(meta.get("score"))
        if meta_score is not None:
            scores.append(meta_score)
        frame_breakdown.append(
            {
                "id": fid,
                "metadata_score": meta_score,
                "search_score": candidate_lookup.get(fid),
                "timestamp": _safe_float(meta.get("timestamp")),
                "stage": meta.get("stage"),
            }
        )
    score_sum = float(sum(scores)) if scores else 0.0
    scored_frames = len(scores)
    average_score = score_sum / scored_frames if scored_frames else 0.0
    normalized_score = max(0.0, min(100.0, average_score))
    return {
        "score_sum": score_sum,
        "scored_frames": scored_frames,
        "average_score": average_score,
        "normalized_score": normalized_score,
        "frames": frame_breakdown,
    }


async def _select_top_camera_frames(
    camera_id: str,
    max_frames: Optional[int] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    frames, frame_catalog = await _load_camera_metadata(camera_id)
    sortable: List[Tuple[str, float, float, Dict[str, Any]]] = []
    for frame in frames:
        frame_id = _normalize_frame_id(frame)
        if not frame_id:
            continue
        score = _safe_float(frame.get("score"))
        if score is None:
            score = _safe_float(frame.get("intensity"))
        timestamp = _safe_float(frame.get("timestamp")) or 0.0
        sortable.append((frame_id, score if score is not None else float("-inf"), timestamp, frame))
    if not sortable:
        return [], {}, frames
    sortable.sort(key=lambda item: (item[1], item[2]), reverse=True)
    selected = sortable[:max_frames] if (max_frames is not None and max_frames > 0) else sortable
    frame_ids = [item[0] for item in selected]
    metadata_map: Dict[str, Dict[str, Any]] = {}
    for fid, _score, ts, data in selected:
        base = frame_catalog.get(fid)
        if isinstance(base, dict):
            record: Dict[str, Any] = dict(base)
        elif isinstance(data, dict):
            record = dict(data)
        else:
            record = {}
        record["id"] = fid
        if "timestamp" not in record and ts is not None:
            record["timestamp"] = ts
        metadata_map[fid] = record
    return frame_ids, metadata_map, frames


@router.post("/summarize")
async def summarize_camera(req: CameraSummaryRequest):
    # Phi-4 API has a limit of 5 images per request
    keyframe_ids, metadata_map, all_frames = await _select_top_camera_frames(req.camera_id, max_frames=5)
    if not keyframe_ids:
        raise HTTPException(status_code=404, detail=f"No keyframes available for camera {req.camera_id}")
    store = get_metadata_store()
    store[req.camera_id] = metadata_map
    pipeline = get_rag_pipeline()
    try:
        result = await pipeline.answer_with_video(
            req.camera_id,
            SUMMARY_PROMPT,
            keyframe_ids,
            mode="summary",
            metadata_override=metadata_map,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    summary_text = result.get("answer")
    return {
        "camera_id": req.camera_id,
        "summary": summary_text,
        "keyframes": result.get("used_keyframes", []),
        "context_frames": result.get("context_frames", []),
        "retrieval": {
            "camera_id": req.camera_id,
            "strategy": "azure-score-top",
            "total_available": len(all_frames),
            "selected": _build_retrieval_records(keyframe_ids, metadata_map),
        },
        "scoring": _build_scoring_summary(keyframe_ids, metadata_map),
    }


@router.post("/reason")
async def reason_camera(req: CameraReasoningRequest):
    frames, metadata_map = await _load_camera_metadata(req.camera_id)
    if not frames:
        raise HTTPException(status_code=404, detail=f"No keyframes available for camera {req.camera_id}")

    store = get_metadata_store()
    if frames:
        store[req.camera_id] = metadata_map

    vector_entries: List[Tuple[str, List[float]]] = []
    for frame in frames:
        fid = _normalize_frame_id(frame)
        if not fid:
            continue
        embedding = frame.get("embedding") or frame.get("embeddings")
        if isinstance(embedding, list) and embedding:
            try:
                vector_entries.append((fid, [float(x) for x in embedding]))
            except (TypeError, ValueError):
                continue

    index = get_vector_index(req.camera_id)
    index.clear()
    keyframe_ids: List[str] = []
    raw_results: List[Dict[str, Any]] = []
    strategy = "render-semantic"
    if vector_entries:
        index.extend(vector_entries)
        embedding_dim = len(vector_entries[0][1])
        search_hits = index.search_by_text(req.user_query, top_k=REASONING_SEARCH_LIMIT, dimension=embedding_dim)
        seen: set[str] = set()
        for item in search_hits:
            fid = item.get("id")
            if fid and fid in metadata_map and fid not in seen:
                seen.add(fid)
                keyframe_ids.append(fid)
        raw_results = [dict(item) for item in search_hits]

    if not keyframe_ids:
        keyframe_ids, metadata_map, frames = await _select_top_camera_frames(req.camera_id)
        strategy = "score-fallback"
    else:
        metadata_map = {fid: metadata_map.get(fid, {}) for fid in keyframe_ids}
    store[req.camera_id] = metadata_map
    all_frames = frames
    if not keyframe_ids:
        raise HTTPException(status_code=404, detail=f"No keyframes available for camera {req.camera_id}")
    pipeline = get_rag_pipeline()
    try:
        result = await pipeline.answer_with_video(
            req.camera_id,
            req.user_query,
            keyframe_ids,
            mode="reasoning",
            metadata_override=metadata_map,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    reasoning_text = result.get("answer")
    return {
        "camera_id": req.camera_id,
        "user_query": req.user_query,
        "reasoning": reasoning_text,
        "keyframes": result.get("used_keyframes", []),
        "context_frames": result.get("context_frames", []),
        "retrieval": {
            "camera_id": req.camera_id,
            "strategy": strategy,
            "query": req.user_query,
            "total_available": len(all_frames),
            "selected": _build_retrieval_records(keyframe_ids, metadata_map),
            "candidates": raw_results if strategy == "render-semantic" else None,
        },
        "scoring": _build_scoring_summary(
            keyframe_ids,
            metadata_map,
            raw_results if strategy == "render-semantic" else None,
        ),
    }
