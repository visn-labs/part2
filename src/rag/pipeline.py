import os
import base64
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import httpx

from ..storage.azure_client import BaseKeyframeStorage
from ..prompts import templates

class RagPipeline:
    def __init__(self, storage: BaseKeyframeStorage, prompts, metadata_store, index):
        self.storage = storage
        self.prompts = prompts
        self.metadata_store = metadata_store
        self.index = index
        self.model_endpoint = os.getenv("PHI4_ENDPOINT", "http://localhost:8001/v1/chat/completions")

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
        images = []
        store_bucket: Dict[str, Any] = {}
        if isinstance(self.metadata_store, dict):
            store_bucket = self.metadata_store.get(video_id, {})
        for fid in ids:
            data = await self.storage.get_keyframe(video_id, fid)
            meta_record = metadata_overrides.get(fid) if metadata_overrides else None
            if not meta_record and store_bucket:
                meta_record = store_bucket.get(fid)
            if not meta_record:
                meta_record = await self.storage.get_metadata(video_id, fid)
            meta = self._extract_metadata(meta_record)
            if data or meta:
                payload = {
                    "id": fid,
                    "metadata": meta,
                }
                if data:
                    payload["base64"] = base64.b64encode(data).decode("utf-8")
                images.append(payload)
        return images

    def _frame_summary(self, frame: Dict[str, Any]) -> str:
        frame_id = frame.get("id") or "unknown"
        meta = frame.get("metadata") or {}
        pieces: List[str] = []
        desc = meta.get("description") or meta.get("caption") or meta.get("summary")
        if desc:
            pieces.append(str(desc))
        objects = meta.get("objects") or meta.get("objectsDetected") or meta.get("objects_detected")
        if isinstance(objects, list):
            labels: List[str] = []
            for obj in objects:
                if isinstance(obj, dict):
                    label = obj.get("label") or obj.get("type")
                    count = obj.get("count") or obj.get("quantity")
                    if label and count:
                        labels.append(f"{count} {label}")
                    elif label:
                        labels.append(str(label))
            if labels:
                pieces.append("Objects: " + ", ".join(labels))
        anomalies = meta.get("anomalies") or meta.get("anomaliesDetected") or meta.get("anomalies_detected")
        if isinstance(anomalies, list):
            anomaly_labels = []
            for entry in anomalies:
                if isinstance(entry, dict):
                    label = entry.get("type") or entry.get("label")
                    severity = entry.get("severity")
                    if label and severity:
                        anomaly_labels.append(f"{label} (severity {severity})")
                    elif label:
                        anomaly_labels.append(str(label))
            if anomaly_labels:
                pieces.append("Anomalies: " + ", ".join(anomaly_labels))
        summary = "; ".join(pieces) if pieces else "No description provided"
        return f"[{frame_id}] {summary}"

    def _collect_events(self, images: Sequence[Dict[str, Any]]) -> List[str]:
        events: List[str] = []
        for img in images:
            frame_id = img.get("id") or "unknown"
            meta = img.get("metadata") or {}
            for key in ("events", "eventsDetected", "events_detected"):
                items = meta.get(key)
                if not isinstance(items, list):
                    continue
                for entry in items:
                    if not isinstance(entry, dict):
                        continue
                    label = entry.get("type") or entry.get("label") or entry.get("description")
                    timestamps = entry.get("timestamps") or entry.get("timestamp")
                    if isinstance(timestamps, list):
                        ts_list = [str(round(float(t), 2)) for t in timestamps[:3] if isinstance(t, (int, float))]
                        ts_repr = ", ".join(ts_list) if ts_list else "unspecified"
                    elif isinstance(timestamps, (int, float)):
                        ts_repr = str(round(float(timestamps), 2))
                    else:
                        ts_repr = "unspecified"
                    label = label or "event"
                    events.append(f"{label} at {ts_repr} (frame {frame_id})")
        return events

    def _collect_reasoning_facts(self, images: Sequence[Dict[str, Any]]) -> List[str]:
        facts: List[str] = []
        for img in images:
            frame_id = img.get("id") or "unknown"
            meta = img.get("metadata") or {}
            base = meta.get("description") or meta.get("caption")
            if base:
                facts.append(f"Frame {frame_id}: {base}")
            objects = meta.get("objects") or meta.get("objectsDetected") or meta.get("objects_detected")
            if isinstance(objects, list):
                labels: List[str] = []
                for entry in objects:
                    if isinstance(entry, dict):
                        label = entry.get("label") or entry.get("type")
                        count = entry.get("count") or entry.get("quantity")
                        if label and count:
                            labels.append(f"{count} {label}")
                        elif label:
                            labels.append(str(label))
                if labels:
                    facts.append(f"Frame {frame_id}: objects detected - {', '.join(labels)}")
            anomalies = meta.get("anomalies") or meta.get("anomaliesDetected")
            if isinstance(anomalies, list):
                anomaly_labels = []
                for entry in anomalies:
                    if isinstance(entry, dict):
                        label = entry.get("type") or entry.get("label")
                        if label:
                            anomaly_labels.append(str(label))
                if anomaly_labels:
                    facts.append(f"Frame {frame_id}: anomalies - {', '.join(anomaly_labels)}")
        return facts

    def _build_messages(self, query: str, images: List[Dict[str, Any]], mode: Optional[str] = None):
        if mode == "reasoning":
            facts = self._collect_reasoning_facts(images)
            return templates.build_reasoning_prompt(query, facts)
        frame_descriptions = [self._frame_summary(img) for img in images]
        events = self._collect_events(images)
        if mode == "summary":
            return templates.build_summary_prompt(query, events, frame_descriptions)
        # default to summary-style prompting for question answering as well
        return templates.build_summary_prompt(query, events, frame_descriptions)

    async def _call_model(self, messages):
        # Placeholder generic OpenAI-compatible call
        async with httpx.AsyncClient(timeout=60) as client:
            try:
                resp = await client.post(self.model_endpoint, json={
                    "model": "phi-4-multimodal-instruct",
                    "messages": messages,
                })
                resp.raise_for_status()
                data = resp.json()
                # Try to parse choices
                choices = data.get("choices") or []
                if choices:
                    return choices[0].get("message", {}).get("content", "")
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
