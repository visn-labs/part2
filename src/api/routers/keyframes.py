from fastapi import APIRouter, HTTPException, Response
from ..dependencies import get_storage

router = APIRouter()

@router.get("/{video_id}/{frame_id}")
async def get_keyframe(video_id: str, frame_id: str):
    storage = get_storage()
    data = await storage.get_keyframe(video_id, frame_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Keyframe not found")
    return Response(content=data, media_type="image/jpeg")
