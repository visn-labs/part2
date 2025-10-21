from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...config import get_settings

router = APIRouter()


class FrameScoreOut(BaseModel):
    frame_id: Optional[str] = Field(default=None, description="Keyframe identifier")
    timestamp: Optional[float] = Field(default=None, description="Frame timestamp in seconds")
    stage: Optional[str] = Field(default=None, description="Keyframe stage label if present")
    score: Optional[float] = Field(default=None, description="Frame-level score")


class VideoScoreOut(BaseModel):
    video_id: Optional[str] = Field(default=None, description="Video identifier returned by backend")
    camera_id: str = Field(..., description="Camera identifier provided in the request")
    frame_count: int = Field(..., ge=0, description="Total frames returned")
    scored_frames: int = Field(..., ge=0, description="Frames that carried a numeric score")
    score_sum: float = Field(..., description="Sum of frame scores")
    average_score: float = Field(..., description="Average frame score prior to normalization")
    normalized_score: float = Field(..., ge=0.0, le=100.0, description="Score normalized to a 0-100 scale")
    frames: List[FrameScoreOut] = Field(default_factory=list, description="Frame-level score breakdown")


class ScoreSummaryResponse(BaseModel):
    camera_id: str
    source_url: str
    retrieved_at: datetime
    videos: List[VideoScoreOut]


def _extract_videos(payload: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return
    if isinstance(payload, dict):
        for key in ("videos", "data", "items", "results"):
            nested = payload.get(key)
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, dict):
                        yield item
                return
        yield payload


def _collect_frame_scores(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    images = entry.get("images")
    if isinstance(images, dict):
        for key in ("keyFrames", "keyframes", "frames", "items"):
            frames = images.get(key)
            if isinstance(frames, list):
                return [f for f in frames if isinstance(f, dict)]
    for key in ("keyFrames", "keyframes", "frames", "items"):
        frames = entry.get(key)
        if isinstance(frames, list):
            return [f for f in frames if isinstance(f, dict)]
    return []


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


@router.get("/scores/{camera_id}", response_model=ScoreSummaryResponse)
async def summarize_scores(camera_id: str):
    settings = get_settings()
    base_url = settings.render_backend_base_url
    if not base_url:
        raise HTTPException(status_code=500, detail="RENDER_BACKEND_BASE_URL environment variable is not configured")
    base_url = base_url.rstrip("/")
    videos_url = f"{base_url}/videos"
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            resp = await client.get(videos_url, params={"camId": camera_id})
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code=exc.response.status_code, detail=f"Failed to fetch metadata: {exc}") from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"Unable to reach metadata service: {exc}") from exc
    payload = resp.json()
    videos: List[VideoScoreOut] = []
    for entry in _extract_videos(payload):
        frames = _collect_frame_scores(entry)
        frame_models: List[FrameScoreOut] = []
        scores: List[float] = []
        for frame in frames:
            score_val = _safe_float(frame.get("score"))
            if score_val is not None:
                scores.append(score_val)
            raw_frame_id = frame.get("frameId") or frame.get("frame_id") or frame.get("id")
            frame_id = str(raw_frame_id) if raw_frame_id not in (None, "") else None
            frame_models.append(
                FrameScoreOut(
                    frame_id=frame_id,
                    timestamp=_safe_float(frame.get("timestamp")),
                    stage=frame.get("stage"),
                    score=score_val,
                )
            )
        score_sum = float(sum(scores)) if scores else 0.0
        scored_frames = len(scores)
        frame_count = len(frames)
        average = score_sum / scored_frames if scored_frames else 0.0
        normalized = max(0.0, min(100.0, average))
        videos.append(
            VideoScoreOut(
                video_id=entry.get("videoId") or entry.get("video_id") or entry.get("id"),
                camera_id=camera_id,
                frame_count=frame_count,
                scored_frames=scored_frames,
                score_sum=score_sum,
                average_score=average,
                normalized_score=normalized,
                frames=frame_models,
            )
        )
    if not videos:
        raise HTTPException(status_code=404, detail=f"No video score data found for camera {camera_id}")
    return ScoreSummaryResponse(
        camera_id=camera_id,
        source_url=videos_url,
        retrieved_at=datetime.now(timezone.utc),
        videos=videos,
    )
