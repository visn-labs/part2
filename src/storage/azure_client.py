import os
import json
from functools import lru_cache
from typing import Optional, Dict, Any, List, Iterable
from urllib.parse import urlparse, urlunparse

import httpx

try:
    from azure.storage.blob import BlobServiceClient  # type: ignore
except Exception:  # pragma: no cover
    BlobServiceClient = None  # type: ignore

class BaseKeyframeStorage:
    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]: ...
    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]: ...
    async def list_keyframes(self, video_id: str) -> List[Dict[str, Any]]: ...

def _iter_render_videos(payload: Any) -> Iterable[Dict[str, Any]]:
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


def _collect_render_frames(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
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


def _resolve_render_videos_url(base_url: str) -> str:
    trimmed = base_url.strip().rstrip("/")
    if not trimmed:
        return "/api/videos"

    parsed = urlparse(trimmed)

    # Base might omit scheme (unlikely for production); handle gracefully by simple suffix logic
    if not parsed.scheme and not parsed.netloc:
        if trimmed.endswith("/videos"):
            return trimmed
        if trimmed.endswith("/api"):
            return f"{trimmed}/videos"
        return f"{trimmed}/api/videos"

    path = parsed.path.rstrip("/")
    if path.endswith("/videos"):
        target_path = path
    elif path.endswith("/api") or path == "/api":
        target_path = f"{path}/videos"
    elif path:
        target_path = f"{path}/videos"
    else:
        target_path = "/api/videos"

    clean = parsed._replace(path=target_path, params="", query="", fragment="")
    return urlunparse(clean)


class AzureKeyframeStorage(BaseKeyframeStorage):
    def __init__(self, blob_client, keyframe_container: str, metadata_container: str,
                 prefix: str = "", image_subdirs: Optional[List[str]] = None,
                 metadata_subdirs: Optional[List[str]] = None,
                 aggregate_files: Optional[List[str]] = None,
                 video_root: Optional[str] = None,
                 render_backend_base_url: Optional[str] = None):
        self._svc = blob_client
        self.keyframe_container = keyframe_container
        self.metadata_container = metadata_container
        self.prefix = prefix.strip("/") if prefix else ""
        self.image_subdirs = image_subdirs or ["images", "keyframes"]
        self.metadata_subdirs = metadata_subdirs or ["metadata", "keyframes_metadata"]
        root = (video_root if video_root is not None else os.getenv("AZURE_KEYFRAME_VIDEO_ROOT", "keyframes")) or ""
        self.video_root = root.strip("/")
        # ordered list of possible aggregated metadata file names inside a metadata subdir
        self.aggregate_files = aggregate_files or ["metadata.json", "index.json", "frames.json"]
        self._aggregate_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.render_backend_base_url = render_backend_base_url.rstrip("/") if render_backend_base_url else None
        self._http_timeout = 60

    @classmethod
    def from_env(cls):
        # Accept both naming conventions for compatibility
        conn = os.getenv("AZURE_BLOB_CONNECTION_STRING") or os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        keyframe_container = os.getenv("AZURE_BLOB_CONTAINER") or "keyframes"
        metadata_container = os.getenv("AZURE_METADATA_CONTAINER") or keyframe_container
        prefix = os.getenv("AZURE_KEYFRAME_PREFIX", "")
        image_subdirs = os.getenv("AZURE_IMAGE_SUBDIRS")
        metadata_subdirs = os.getenv("AZURE_METADATA_SUBDIRS")
        aggregate_files = os.getenv("AZURE_METADATA_AGGREGATES")
        video_root = os.getenv("AZURE_KEYFRAME_VIDEO_ROOT", "keyframes")
        render_backend_base_url = os.getenv("RENDER_BACKEND_BASE_URL")
        def split(v: Optional[str]):
            return [p.strip() for p in v.split(",") if p.strip()] if v else None
        settings_conn = None
        settings_keyframe_container = None
        settings_metadata_container = None
        settings_render_backend = None
        try:  # Late import to avoid circular dependency at module import time
            from ..config import get_settings  # type: ignore
            settings = get_settings()
            settings_conn = settings.azure_blob_connection_string
            settings_keyframe_container = settings.azure_blob_container
            settings_metadata_container = settings.azure_metadata_container
            settings_render_backend = settings.render_backend_base_url
        except Exception:
            settings_conn = None
        if not conn and settings_conn:
            conn = settings_conn
        if settings_keyframe_container:
            keyframe_container = settings_keyframe_container
        if settings_metadata_container:
            metadata_container = settings_metadata_container
        if settings_render_backend:
            render_backend_base_url = settings_render_backend
        if conn and BlobServiceClient:
            svc = BlobServiceClient.from_connection_string(conn)
            return cls(
                svc,
                keyframe_container,
                metadata_container,
                prefix=prefix,
                image_subdirs=split(image_subdirs) or None,
                metadata_subdirs=split(metadata_subdirs) or None,
                aggregate_files=split(aggregate_files) or None,
                video_root=video_root,
                render_backend_base_url=render_backend_base_url,
            )
        # fallback to local mock mirroring same env semantics
        return LocalKeyframeStorage(
            base_path=os.getenv("LOCAL_KEYFRAMES_PATH", "./data/keyframes"),
            prefix=prefix,
            image_subdirs=split(image_subdirs) or None,
            metadata_subdirs=split(metadata_subdirs) or None,
            aggregate_files=split(aggregate_files) or None,
            video_root=video_root,
            render_backend_base_url=render_backend_base_url,
        )

    def _join(self, *parts: str) -> str:
        return "/".join([p.strip("/") for p in parts if p and p.strip("/")])

    def _video_base(self, video_id: str) -> str:
        segments = []
        if self.prefix:
            segments.append(self.prefix)
        if self.video_root:
            segments.append(self.video_root)
        segments.append(video_id)
        return self._join(*segments)

    async def _load_aggregate_for_video(self, video_id: str):
        if video_id in self._aggregate_cache:
            return
        by_id: Dict[str, Dict[str, Any]] = {}
        if BlobServiceClient and self._svc is not None:
            base = self._video_base(video_id)
            for msub in self.metadata_subdirs:
                for fname in self.aggregate_files:
                    blob_path = self._join(base, msub, fname)
                    try:
                        blob = self._svc.get_blob_client(self.metadata_container, blob_path)
                        data = blob.download_blob().readall()
                        parsed = json.loads(data)
                        if isinstance(parsed, list):
                            for rec in parsed:
                                fid = rec.get("id") or rec.get("frame_id")
                                if fid:
                                    by_id[str(fid)] = rec
                        elif isinstance(parsed, dict):
                            is_dict_of_dicts = all(isinstance(v, dict) for v in parsed.values())
                            if is_dict_of_dicts and not any(k in parsed for k in ("frames", "items")):
                                by_id = {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
                            else:
                                for key in ("frames", "items", "data"):
                                    arr = parsed.get(key)
                                    if isinstance(arr, list):
                                        for rec in arr:
                                            if isinstance(rec, dict):
                                                fid = rec.get("id") or rec.get("frame_id")
                                                if fid:
                                                    by_id[str(fid)] = rec
                        if by_id:
                            self._aggregate_cache[video_id] = by_id
                            return
                    except Exception:
                        continue
        if not by_id and self.render_backend_base_url:
            render_map = await self._fetch_render_metadata(video_id)
            if render_map:
                self._aggregate_cache[video_id] = render_map
                return
        self._aggregate_cache[video_id] = {}

    async def _fetch_render_metadata(self, camera_id: str) -> Dict[str, Dict[str, Any]]:
        if not self.render_backend_base_url:
            return {}
        url = _resolve_render_videos_url(self.render_backend_base_url)
        try:
            async with httpx.AsyncClient(timeout=self._http_timeout) as client:
                resp = await client.get(url, params={"camId": camera_id})
                resp.raise_for_status()
        except (httpx.HTTPError, ValueError):
            return {}
        try:
            payload = resp.json()
        except ValueError:
            return {}
        frame_map: Dict[str, Dict[str, Any]] = {}
        for item in _iter_render_videos(payload):
            for frame in _collect_render_frames(item):
                fid = frame.get("frameId") or frame.get("frame_id") or frame.get("id")
                if not fid:
                    continue
                fid_str = str(fid)
                entry = dict(frame)
                entry.setdefault("id", fid_str)
                frame_map[fid_str] = entry
        return frame_map

    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]:
        if (not BlobServiceClient or self._svc is None) and not self.render_backend_base_url:
            return None
        base = self._video_base(video_id)
        # probe each candidate subdir
        for sub in self.image_subdirs:
            blob_path = self._join(base, sub, f"{frame_id}.jpg")
            try:
                blob = self._svc.get_blob_client(self.keyframe_container, blob_path)
                return blob.download_blob().readall()
            except Exception:
                continue
        return None

    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        if not BlobServiceClient:
            return None
        await self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        if frame_id in agg:
            return agg[frame_id]
        base = self._video_base(video_id)
        for sub in self.metadata_subdirs:
            blob_path = self._join(base, sub, f"{frame_id}.json")
            try:
                blob = self._svc.get_blob_client(self.metadata_container, blob_path)
                data = blob.download_blob().readall()
                return json.loads(data)
            except Exception:
                continue
        return None

    async def list_keyframes(self, video_id: str) -> List[Dict[str, Any]]:
        if (not BlobServiceClient or self._svc is None) and not self.render_backend_base_url:
            return []
        await self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        results: List[Dict[str, Any]] = []
        if agg:
            for fid, meta in agg.items():
                record = dict(meta) if isinstance(meta, dict) else {}
                record.setdefault("id", fid)
                results.append(record)
            return results
        # Fallback: enumerate JSON blobs within metadata subdirectories
        base = self._video_base(video_id)
        try:
            container_client = self._svc.get_container_client(self.metadata_container)
        except Exception:
            return results
        for sub in self.metadata_subdirs:
            prefix = self._join(base, sub)
            try:
                for blob in container_client.list_blobs(name_starts_with=prefix):
                    name = getattr(blob, "name", "")
                    if not name.lower().endswith(".json"):
                        continue
                    try:
                        blob_client = self._svc.get_blob_client(self.metadata_container, name)
                        data = json.loads(blob_client.download_blob().readall())
                        fid = data.get("id") or data.get("frame_id") or os.path.splitext(os.path.basename(name))[0]
                        if fid:
                            record = dict(data) if isinstance(data, dict) else {"raw": data}
                            record.setdefault("id", str(fid))
                            results.append(record)
                    except Exception:
                        continue
            except Exception:
                continue
        return results

class LocalKeyframeStorage(BaseKeyframeStorage):
    def __init__(self, base_path: str, prefix: str = "", image_subdirs: Optional[List[str]] = None,
                 metadata_subdirs: Optional[List[str]] = None, aggregate_files: Optional[List[str]] = None,
                 video_root: Optional[str] = None, render_backend_base_url: Optional[str] = None):
        self.base_path = base_path
        self.prefix = prefix.strip("/") if prefix else ""
        self.image_subdirs = image_subdirs or ["images", "keyframes"]
        self.metadata_subdirs = metadata_subdirs or ["metadata", "keyframes_metadata"]
        self.aggregate_files = aggregate_files or ["metadata.json", "index.json", "frames.json"]
        root = (video_root if video_root is not None else os.getenv("AZURE_KEYFRAME_VIDEO_ROOT", "keyframes")) or ""
        self.video_root = root.strip("/")
        self._aggregate_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.render_backend_base_url = render_backend_base_url.rstrip("/") if render_backend_base_url else None

    def _join_fs(self, *parts: str) -> str:
        return os.path.join(*[p for p in parts if p])

    def _video_base(self, video_id: str) -> str:
        # mirror cloud path: <base>/<prefix?>/keyframes/<video_id>
        segs = [self.base_path]
        if self.prefix:
            segs.append(self.prefix)
        if self.video_root:
            segs.append(self.video_root)
        segs.append(video_id)
        return os.path.join(*segs)

    def _load_aggregate_for_video(self, video_id: str):
        if video_id in self._aggregate_cache:
            return
        base = self._video_base(video_id)
        for msub in self.metadata_subdirs:
            dir_path = self._join_fs(base, msub)
            if not os.path.isdir(dir_path):
                continue
            for fname in self.aggregate_files:
                fpath = self._join_fs(dir_path, fname)
                if os.path.isfile(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as fh:
                            parsed = json.load(fh)
                        by_id: Dict[str, Dict[str, Any]] = {}
                        if isinstance(parsed, list):
                            for rec in parsed:
                                if isinstance(rec, dict):
                                    fid = rec.get("id") or rec.get("frame_id")
                                    if fid:
                                        by_id[str(fid)] = rec
                        elif isinstance(parsed, dict):
                            is_dict_of_dicts = all(isinstance(v, dict) for v in parsed.values())
                            if is_dict_of_dicts and not any(k in parsed for k in ("frames", "items")):
                                by_id = {str(k): v for k, v in parsed.items() if isinstance(v, dict)}
                            else:
                                for key in ("frames", "items", "data"):
                                    arr = parsed.get(key)
                                    if isinstance(arr, list):
                                        for rec in arr:
                                            if isinstance(rec, dict):
                                                fid = rec.get("id") or rec.get("frame_id")
                                                if fid:
                                                    by_id[str(fid)] = rec
                        self._aggregate_cache[video_id] = by_id
                        return
                    except Exception:
                        continue
        self._aggregate_cache[video_id] = {}

    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]:
        base = self._video_base(video_id)
        for sub in self.image_subdirs:
            path = self._join_fs(base, sub, f"{frame_id}.jpg")
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    return f.read()
        return None

    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        if frame_id in agg:
            return agg[frame_id]
        base = self._video_base(video_id)
        for sub in self.metadata_subdirs:
            path = self._join_fs(base, sub, f"{frame_id}.json")
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
        return None

    async def list_keyframes(self, video_id: str) -> List[Dict[str, Any]]:
        self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        results: List[Dict[str, Any]] = []
        if agg:
            for fid, meta in agg.items():
                record = dict(meta) if isinstance(meta, dict) else {}
                record.setdefault("id", fid)
                results.append(record)
            return results
        base = self._video_base(video_id)
        for sub in self.metadata_subdirs:
            dir_path = self._join_fs(base, sub)
            if not os.path.isdir(dir_path):
                continue
            for fname in os.listdir(dir_path):
                if not fname.lower().endswith(".json"):
                    continue
                fpath = self._join_fs(dir_path, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    fid = data.get("id") or data.get("frame_id") or os.path.splitext(fname)[0]
                    if fid:
                        record = dict(data) if isinstance(data, dict) else {"raw": data}
                        record.setdefault("id", str(fid))
                        results.append(record)
                except Exception:
                    continue
        return results
