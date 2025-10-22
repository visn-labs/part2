import base64
from typing import Any, Dict, List, Optional
import httpx

from ..config import get_settings
from ..storage.azure_client import BaseKeyframeStorage
from ..prompts import templates


class RagPipeline:
    def __init__(self, storage: BaseKeyframeStorage, prompts, metadata_store, index):
        self.storage = storage
        self.prompts = prompts
        self.metadata_store = metadata_store
        self.index = index
        settings = get_settings()
        endpoint = settings.phi4_endpoint or "http://localhost:8001/v1/chat/completions"
        self.model_endpoint: str = endpoint
        self.model_api_key = settings.phi4_api_key
        
        self._default_headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.model_api_key:
            self._default_headers.update(
                {
                    "Authorization": f"Bearer {self.model_api_key}",
                    "api-key": self.model_api_key,
                }
            )

    def _extract_metadata(self, record: Any) -> Dict[str, Any]:
        if not record:
            return {}
        if isinstance(record, dict):
            if isinstance(record.get("metadata"), dict):
                return dict(record["metadata"])
            if isinstance(record.get("data"), dict):
                return dict(record["data"])
            return dict(record)
        return {"value": record}

    async def _fetch_images(
        self,
        video_id: str,
        ids: List[str],
        metadata_overrides: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        images: List[Dict[str, Any]] = []
        missing_data: List[str] = []
        store_bucket: Dict[str, Any] = {}
        if isinstance(self.metadata_store, dict):
            store_bucket = self.metadata_store.get(video_id, {})
        for fid in ids:
            meta_record = metadata_overrides.get(fid) if metadata_overrides else None
            if not meta_record and store_bucket:
                meta_record = store_bucket.get(fid)
            if not meta_record:
                meta_record = await self.storage.get_metadata(video_id, fid)
            meta = self._extract_metadata(meta_record)

            data = await self.storage.get_keyframe(video_id, fid)
            
            if not data:
                data = await self.storage.get_keyframe_from_metadata(video_id, fid, meta)
            
            if not data:
                data = await self._download_image_from_metadata(meta)

            if not data:
                missing_data.append(fid)
                continue

            payload = {
                "id": fid,
                "metadata": meta,
                "base64": base64.b64encode(data).decode("utf-8"),
            }
            images.append(payload)
        if missing_data:
            raise ValueError(
                "Missing image bytes for keyframes: " + ", ".join(sorted(set(missing_data)))
            )
        return images

    async def _download_image_from_metadata(self, meta: Optional[Dict[str, Any]]) -> Optional[bytes]:
        if not meta:
            return None

        def _extract_url(record: Dict[str, Any]) -> Optional[str]:
            candidate_keys = [
                "blobSasUrl",
                "blob_sas_url",
                "sasUrl",
                "signedUrl",
                "blobSignedUrl",
                "blob_signed_url",
                "blobUrl",
                "blob_url",
                "imageUrl",
                "image_url",
                "thumbnailUrl",
                "thumbnail_url",
                "url",
            ]
            for key in candidate_keys:
                value = record.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            paths = record.get("paths")
            if isinstance(paths, dict):
                for key in candidate_keys:
                    value = paths.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
            return None

        async def _http_get(url: str) -> Optional[bytes]:
            try:
                async with httpx.AsyncClient(timeout=60) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    data = resp.content
                    if data:
                        return data
            except (httpx.HTTPError, ValueError):
                return None
            return None

        url = _extract_url(meta)
        if not url or not url.lower().startswith(("http://", "https://")):
            return None

        return await _http_get(url)

    def _build_messages(self, query: str, images: List[Dict[str, Any]], mode: Optional[str] = None):
        if not images:
            raise ValueError("No images provided for prompt construction")

        if mode == "reasoning":
            system_prompt = templates.SYSTEM_REASONING
            task_text = "Answer the user's question using only the visual evidence in the provided keyframes."
            query_text = f"QUESTION: {query}" if query else "QUESTION: (not provided)"
        elif mode == "summary":
            system_prompt = templates.SYSTEM_SUMMARY
            task_text = "Review the camera keyframe images and produce a concise, factual summary in 2-4 sentences."
            query_text = f"TASK: {query}" if query else "TASK: Provide a concise summary of recent activity."
        else:
            system_prompt = templates.SYSTEM_SUMMARY
            task_text = "Use the camera keyframe images to address the user's request."
            query_text = f"REQUEST: {query}" if query else "REQUEST: (not provided)"

        user_content: List[Dict[str, Any]] = [
            {"type": "text", "text": task_text},
            {"type": "text", "text": query_text},
        ]

        for idx, image in enumerate(images, start=1):
            frame_id = image.get("id") or f"frame_{idx}"
            base64_data = image.get("base64")
            if not base64_data:
                raise ValueError(f"Missing base64 data for keyframe {frame_id}")
            user_content.append(
                {"type": "text", "text": f"Keyframe {idx} (id: {frame_id})"}
            )
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_data}",
                    },
                }
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    async def _call_model(self, messages):
        # Placeholder generic OpenAI-compatible call
        async with httpx.AsyncClient(timeout=60) as client:
            try:
                payload = {
                    "model": "Phi-4-multimodal-instruct",
                    "messages": messages,
                    "max_tokens": 1000,
                }
                resp = await client.post(
                    self.model_endpoint,
                    json=payload,
                    headers=dict(self._default_headers),
                )
                resp.raise_for_status()
                data = resp.json()
                # Try to parse choices
                choices = data.get("choices") or []
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        parts = []
                        for item in content:
                            if isinstance(item, dict):
                                text_val = item.get("text")
                                if text_val:
                                    parts.append(str(text_val))
                        if parts:
                            return "\n".join(parts)
                    if choices[0].get("text"):
                        return choices[0]["text"]
                    return message
                return data
            except Exception as e:
                return {"error": str(e)}

    async def answer(self, query: str, keyframe_ids: List[str]):
        # Backward compatibility path (no video context) - not advised
        raise ValueError("Video-scoped answer requires video_id. Use answer_with_video().")

    async def answer_with_video(
        self,
        video_id: str,
        query: str,
        keyframe_ids: List[str],
        *,
        mode: Optional[str] = None,
        metadata_override: Optional[Dict[str, Any]] = None,
    ):
        if not keyframe_ids:
            raise ValueError("No keyframe ids provided")
        images = await self._fetch_images(video_id, keyframe_ids, metadata_overrides=metadata_override)
        if not images:
            raise ValueError("No keyframes available for requested ids")
        messages = self._build_messages(query, images, mode=mode)
        model_output = await self._call_model(messages)
        return {
            "video_id": video_id,
            "camera_id": video_id,
            "query": query,
            "used_keyframes": [i["id"] for i in images],
            "mode": mode or "qa",
            "context_frames": [
                {
                    "id": img["id"],
                    "metadata": img.get("metadata", {}),
                }
                for img in images
            ],
            "answer": model_output
        }
