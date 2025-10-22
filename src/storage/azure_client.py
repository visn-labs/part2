import os
import json
from functools import lru_cache
from typing import Optional, Dict, Any, List, Iterable, Set, Tuple
from urllib.parse import urlparse, urlunparse

import httpx

try:
    from azure.storage.blob import BlobServiceClient  # type: ignore
except Exception:  # pragma: no cover
    BlobServiceClient = None  # type: ignore

class BaseKeyframeStorage:
    async def get_keyframe(self, video_id: str, frame_id: str) -> Optional[bytes]:
        raise NotImplementedError

    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    async def list_keyframes(self, video_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError

    async def get_camera_frames(self, video_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError

    async def get_keyframe_from_metadata(
        self,
        video_id: str,
        frame_id: str,
        metadata: Optional[Dict[str, Any]],
    ) -> Optional[bytes]:
        return None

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


def _clean_identifier(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        value = str(value)
    elif not isinstance(value, str):
        value = str(value)
    clean = value.strip()
    if not clean:
        return None
    if any(ch.isalnum() for ch in clean):
        return clean
    return None


def _strip_media_extension(identifier: str) -> str:
    root, ext = os.path.splitext(identifier)
    if ext.lower() in {".jpg", ".jpeg", ".png", ".gif", ".bmp"}:
        return root
    return identifier


def _candidate_frame_ids(record: Dict[str, Any]) -> List[str]:
    candidates: List[str] = []

    def _add(value: Any):
        cleaned = _clean_identifier(value)
        if not cleaned:
            return
        stripped = _strip_media_extension(cleaned)
        for item in (cleaned, stripped):
            if item and item not in candidates:
                candidates.append(item)

    for key in ("id", "frameId", "frame_id", "frameID"):
        _add(record.get(key))

    for key in (
        "blobName",
        "blob_name",
        "blobPath",
        "blob_path",
        "blob",
        "path",
        "relativePath",
        "relative_path",
        "imagePath",
        "filePath",
        "file_path",
        "fileName",
        "filename",
        "name",
    ):
        value = record.get(key)
        if isinstance(value, str):
            base = os.path.basename(value.strip())
            _add(base)
    paths_meta = record.get("paths")
    if isinstance(paths_meta, dict):
        for key, value in paths_meta.items():
            if isinstance(value, str):
                base = os.path.basename(value.strip())
                _add(base)

    return candidates


def _resolve_render_urls(base_url: str, camera_id: str) -> List[str]:
    if not base_url:
        return []
    trimmed = base_url.strip()
    if not trimmed:
        return []

    candidates: List[str] = []
    template_keys = {
        "{camera_id}": camera_id,
        "{cam_id}": camera_id,
        "{camId}": camera_id,
        "{video_id}": camera_id,
        "{videoId}": camera_id,
    }

    formatted = trimmed
    for token, value in template_keys.items():
        if token in formatted:
            formatted = formatted.replace(token, camera_id)
    if formatted != trimmed:
        candidates.append(formatted)

    parsed = urlparse(trimmed)
    if parsed.scheme and parsed.netloc:
        base_no_query = trimmed.split("?")[0].rstrip("/")
        candidates.append(base_no_query)
        if not base_no_query.endswith("/videos"):
            candidates.append(f"{base_no_query}/videos")
        if "/api" not in base_no_query:
            candidates.append(f"{base_no_query}/api/videos")
    else:
        base_no_query = trimmed.rstrip("/")
        candidates.append(base_no_query)
        if not base_no_query.endswith("/videos"):
            candidates.append(f"{base_no_query}/videos")
        if "/api" not in base_no_query:
            candidates.append(f"{base_no_query}/api/videos")

    # include default relative paths if base looked empty
    if not candidates:
        candidates.append("/api/videos")

    seen: set[str] = set()
    ordered: List[str] = []
    for item in candidates:
        if not item:
            continue
        key = item.rstrip("/")
        if key not in seen:
            seen.add(key)
            ordered.append(key)

    expanded: List[str] = []
    seen_paths: set[str] = set()
    for base in ordered:
        base_clean = base.rstrip("/")
        if not base_clean:
            continue
        if base_clean not in seen_paths:
            seen_paths.add(base_clean)
            expanded.append(base_clean)
        if camera_id and camera_id not in base_clean.split("/")[-1]:
            with_camera = f"{base_clean}/{camera_id}"
            with_camera = with_camera.rstrip("/")
            if with_camera not in seen_paths:
                seen_paths.add(with_camera)
                expanded.append(with_camera)

    return expanded or ordered


def _merge_render_metadata(
    base_map: Dict[str, Dict[str, Any]],
    render_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    if not render_map:
        return base_map

    merged: Dict[str, Dict[str, Any]] = {}

    def _ensure_entry(key: str, prototype: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if key not in merged:
            if isinstance(prototype, dict):
                merged[key] = dict(prototype)
            else:
                merged[key] = {}
        entry = merged[key]
        entry.setdefault("id", key)
        return entry

    for fid, meta in base_map.items():
        entry = _ensure_entry(str(fid), meta if isinstance(meta, dict) else None)
        if isinstance(meta, dict):
            for key, value in meta.items():
                if key == "id":
                    continue
                entry[key] = value

    for fid, record in render_map.items():
        if not isinstance(record, dict):
            continue
        fid_str = str(fid)
        candidates = [fid_str, *(_candidate_frame_ids(record) or [])]
        target_key = next((cid for cid in candidates if cid in merged), None)
        entry = _ensure_entry(target_key or fid_str)
        normalized = dict(record)
        normalized.setdefault("id", entry.get("id", fid_str))
        embedding = normalized.get("embedding") or normalized.get("embeddings")
        if isinstance(embedding, (list, tuple)):
            entry["embedding"] = [float(x) for x in embedding]
        for key, value in normalized.items():
            if key in {"id", "embedding", "embeddings"}:
                continue
            existing = entry.get(key)
            if existing in (None, "", [], {}):
                entry[key] = value
        if "blobName" not in entry and "blob" in normalized and isinstance(normalized["blob"], str):
            entry["blobName"] = normalized["blob"]
    return merged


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
        root = (video_root if video_root is not None else "keyframes") or ""
        self.video_root = root.strip("/")
        # ordered list of possible aggregated metadata file names inside a metadata subdir
        self.aggregate_files = aggregate_files or ["metadata.json", "index.json", "frames.json"]
        self._aggregate_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.render_backend_base_url = render_backend_base_url.rstrip("/") if render_backend_base_url else None
        self._http_timeout = 15.0

    @classmethod
    def from_env(cls):
        # Accept both naming conventions for compatibility
        conn = os.getenv("AZURE_BLOB_CONNECTION_STRING")
        keyframe_container = os.getenv("AZURE_BLOB_CONTAINER") or "keyframes"
        prefix = os.getenv("AZURE_KEYFRAME_PREFIX") or ""
        render_backend_base_url = os.getenv("RENDER_BACKEND_BASE_URL")
        
        settings_conn = None
        settings_keyframe_container = None
        settings_render_backend = None
        try:  # Late import to avoid circular dependency at module import time
            from ..config import get_settings  # type: ignore
            settings = get_settings()
            settings_conn = settings.azure_blob_connection_string
            settings_keyframe_container = settings.azure_blob_container
            settings_render_backend = settings.render_backend_base_url
        except Exception:
            settings_conn = None
        if not conn and settings_conn:
            conn = settings_conn
        if settings_keyframe_container:
            keyframe_container = settings_keyframe_container
        if settings_render_backend:
            render_backend_base_url = settings_render_backend
        
        if conn and BlobServiceClient:
            svc = BlobServiceClient.from_connection_string(conn)
            return cls(
                svc,
                keyframe_container,
                keyframe_container,
                prefix=prefix,
                render_backend_base_url=render_backend_base_url,
            )
        # fallback to local mock with default layout
        return LocalKeyframeStorage(
            base_path="./data/keyframes",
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
                                if not isinstance(rec, dict):
                                    continue
                                fid = rec.get("id") or rec.get("frame_id")
                                if fid:
                                    fid_str = str(fid)
                                    by_id[fid_str] = rec
                                for cid in _candidate_frame_ids(rec):
                                    by_id.setdefault(cid, rec)
                        elif isinstance(parsed, dict):
                            is_dict_of_dicts = all(isinstance(v, dict) for v in parsed.values())
                            if is_dict_of_dicts and not any(k in parsed for k in ("frames", "items")):
                                tmp: Dict[str, Dict[str, Any]] = {}
                                for k, v in parsed.items():
                                    if not isinstance(v, dict):
                                        continue
                                    key = str(k)
                                    tmp[key] = v
                                    for cid in _candidate_frame_ids(v):
                                        tmp.setdefault(cid, v)
                                by_id = tmp
                            else:
                                for key in ("frames", "items", "data"):
                                    arr = parsed.get(key)
                                    if isinstance(arr, list):
                                        for rec in arr:
                                            if isinstance(rec, dict):
                                                fid = rec.get("id") or rec.get("frame_id")
                                                if fid:
                                                    fid_str = str(fid)
                                                    by_id[fid_str] = rec
                                                for cid in _candidate_frame_ids(rec):
                                                    by_id.setdefault(cid, rec)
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
        self._aggregate_cache[video_id] = by_id

    async def _fetch_render_metadata(self, camera_id: str) -> Dict[str, Dict[str, Any]]:
        if not self.render_backend_base_url:
            return {}
        urls = _resolve_render_urls(self.render_backend_base_url, camera_id)
        if not urls:
            return {}
        payload = None
        query_attempts = [
            {"camId": camera_id},
            {"cameraId": camera_id},
            {"camera_id": camera_id},
            {"camera": camera_id},
            {"cameraName": camera_id},
            {"name": camera_id},
            {"videoId": camera_id},
            {"video_id": camera_id},
            {},
        ]
        async with httpx.AsyncClient(timeout=self._http_timeout) as client:
            for url in urls[:3]:  # cap attempts to avoid long stalls
                for params in query_attempts:
                    try:
                        resp = await client.get(url, params=params if params else None)
                        resp.raise_for_status()
                        payload = resp.json()
                        break
                    except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError, ValueError):
                        continue
                if payload is not None:
                    break
        if payload is None:
            return {}
        frame_map: Dict[str, Dict[str, Any]] = {}
        for item in _iter_render_videos(payload):
            for frame in _collect_render_frames(item):
                fid = frame.get("frameId") or frame.get("frame_id") or frame.get("id")
                if not fid:
                    candidates = _candidate_frame_ids(frame)
                    if not candidates:
                        continue
                    fid_str = candidates[0]
                else:
                    fid_str = str(fid)
                entry = dict(frame)
                entry.setdefault("id", fid_str)
                frame_map[fid_str] = entry
                for cid in _candidate_frame_ids(entry):
                    frame_map.setdefault(cid, entry)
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
                data = blob.download_blob().readall()
                return data
            except Exception as e:
                continue
        return None

    async def get_keyframe_from_metadata(
        self,
        video_id: str,
        frame_id: str,
        metadata: Optional[Dict[str, Any]],
    ) -> Optional[bytes]:
        if metadata is None:
            return None
        if not BlobServiceClient or self._svc is None:
            return None

        def _gather_strings(source: Dict[str, Any], keys: List[str]) -> List[str]:
            results: List[str] = []
            for key in keys:
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    results.append(value.strip())
            return results

        container_keys = [
            "blobContainer",
            "container",
            "containerName",
            "container_name",
            "storageContainer",
        ]
        containers: Set[str] = set(_gather_strings(metadata, container_keys))
        paths_meta = metadata.get("paths")
        if isinstance(paths_meta, dict):
            containers.update(_gather_strings(paths_meta, container_keys))

        url_keys = [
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

        path_keys = [
            "blobName",
            "blob_name",
            "blobPath",
            "blob_path",
            "blobRelativePath",
            "blob_relative_path",
            "blob",
            "path",
            "relativePath",
            "relative_path",
            "keyframePath",
            "imagePath",
            "filePath",
            "file_path",
            "filename",
            "fileName",
            "name",
        ]

        raw_names: Set[str] = set(_gather_strings(metadata, path_keys))
        if isinstance(paths_meta, dict):
            raw_names.update(_gather_strings(paths_meta, path_keys))

        for key in url_keys:
            value = metadata.get(key)
            if not value and isinstance(paths_meta, dict):
                value = paths_meta.get(key)
            if isinstance(value, str) and value.strip():
                parsed = urlparse(value.strip())
                if parsed.path:
                    trimmed = parsed.path.lstrip("/")
                    if trimmed:
                        raw_names.add(trimmed)
                        parts = trimmed.split("/", 1)
                        if len(parts) == 2:
                            containers.add(parts[0])
                            raw_names.add(parts[1])

        # Always include configured default container as fallback
        containers.add(self.keyframe_container)
        containers = {c for c in containers if c and "://" not in c}

        # Build blob candidates relative to possible layouts
        # Use a list to preserve priority order - try exact paths first
        blob_candidates: List[Tuple[str, str]] = []
        blob_candidates_set: Set[Tuple[str, str]] = set()
        base = self._video_base(video_id)

        def _add_candidate(container: str, path: str):
            key = (container, path)
            if key not in blob_candidates_set:
                blob_candidates_set.add(key)
                blob_candidates.append(key)

        for name in raw_names:
            normalized = name.replace("\\", "/").strip("/")
            if not normalized:
                continue
            
            # PRIORITY 1: Try the blobName exactly as-is with the configured container
            # This handles cases where blobName includes the container prefix in the path
            _add_candidate(self.keyframe_container, normalized)
            
            # PRIORITY 2: If the path already encodes container, split it out
            if "/" in normalized:
                first, remainder = normalized.split("/", 1)
                if remainder:
                    _add_candidate(first, remainder)
                    _add_candidate(self.keyframe_container, remainder)
            
            # PRIORITY 3: Try with all detected containers
            for container in containers:
                _add_candidate(container, normalized)
            
            # PRIORITY 4: Try constructed paths with video base
            base_path = self._join(base, normalized)
            for container in containers:
                _add_candidate(container, base_path)
            for sub in self.image_subdirs:
                sub_path = self._join(base, sub, normalized)
                for container in containers:
                    _add_candidate(container, sub_path)

        # Ensure direct frame id is also attempted (with typical extensions)
        default_names = [f"{frame_id}.jpg", f"{frame_id}.jpeg", f"{frame_id}.png"]
        for candidate in default_names:
            normalized = candidate.strip("/")
            for container in containers:
                _add_candidate(container, self._join(base, normalized))
                for sub in self.image_subdirs:
                    _add_candidate(container, self._join(base, sub, normalized))

        # Add suffix permutations to account for redundant leading folders
        for container, blob_name in list(blob_candidates):
            parts = [segment for segment in blob_name.split("/") if segment]
            for idx in range(1, len(parts)):
                suffix = "/".join(parts[idx:])
                _add_candidate(container, suffix)
                for sub in self.image_subdirs:
                    _add_candidate(container, self._join(sub, suffix))
                _add_candidate(container, self._join(self.video_root, suffix))

        import logging
        logger = logging.getLogger(__name__)
        
        for container, blob_name in blob_candidates:
            container = container.strip()
            blob_path = blob_name.strip("/")
            if not container or not blob_path:
                continue
            try:
                blob = self._svc.get_blob_client(container, blob_path)
                data = blob.download_blob().readall()
                if data:
                    return data
            except Exception as e:
                continue

        return None

    async def get_metadata(self, video_id: str, frame_id: str) -> Optional[Dict[str, Any]]:
        if not BlobServiceClient:
            return None
        await self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        if frame_id in agg:
            return agg[frame_id]
        for record in agg.values():
            if not isinstance(record, dict):
                continue
            if frame_id in _candidate_frame_ids(record):
                return record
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

    async def get_camera_frames(self, video_id: str) -> List[Dict[str, Any]]:
        await self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        needs_render = self.render_backend_base_url is not None and not any(
            isinstance(meta, dict) and isinstance(meta.get("embedding") or meta.get("embeddings"), (list, tuple))
            for meta in agg.values()
        )
        if self.render_backend_base_url and (needs_render or not agg):
            render_map = await self._fetch_render_metadata(video_id)
            if render_map:
                agg = _merge_render_metadata(agg, render_map)
                self._aggregate_cache[video_id] = agg
        if agg:
            return [dict(item) if isinstance(item, dict) else {"id": fid}
                    for fid, item in agg.items()]
        return await self.list_keyframes(video_id)

class LocalKeyframeStorage(BaseKeyframeStorage):
    def __init__(self, base_path: str, prefix: str = "", image_subdirs: Optional[List[str]] = None,
                 metadata_subdirs: Optional[List[str]] = None, aggregate_files: Optional[List[str]] = None,
                 video_root: Optional[str] = None, render_backend_base_url: Optional[str] = None):
        self.base_path = base_path
        self.prefix = prefix.strip("/") if prefix else ""
        self.image_subdirs = image_subdirs or ["images", "keyframes"]
        self.metadata_subdirs = metadata_subdirs or ["metadata", "keyframes_metadata"]
        self.aggregate_files = aggregate_files or ["metadata.json", "index.json", "frames.json"]
        root = (video_root if video_root is not None else "keyframes") or ""
        self.video_root = root.strip("/")
        self._aggregate_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.render_backend_base_url = render_backend_base_url.rstrip("/") if render_backend_base_url else None
        self._http_timeout = 15.0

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
                                        fid_str = str(fid)
                                        by_id[fid_str] = rec
                                    for cid in _candidate_frame_ids(rec):
                                        by_id.setdefault(cid, rec)
                        elif isinstance(parsed, dict):
                            is_dict_of_dicts = all(isinstance(v, dict) for v in parsed.values())
                            if is_dict_of_dicts and not any(k in parsed for k in ("frames", "items")):
                                tmp: Dict[str, Dict[str, Any]] = {}
                                for k, v in parsed.items():
                                    if not isinstance(v, dict):
                                        continue
                                    key = str(k)
                                    tmp[key] = v
                                    for cid in _candidate_frame_ids(v):
                                        tmp.setdefault(cid, v)
                                by_id = tmp
                            else:
                                for key in ("frames", "items", "data"):
                                    arr = parsed.get(key)
                                    if isinstance(arr, list):
                                        for rec in arr:
                                            if isinstance(rec, dict):
                                                fid = rec.get("id") or rec.get("frame_id")
                                                if fid:
                                                    fid_str = str(fid)
                                                    by_id[fid_str] = rec
                                                for cid in _candidate_frame_ids(rec):
                                                    by_id.setdefault(cid, rec)
                        self._aggregate_cache[video_id] = by_id
                        return
                    except Exception:
                        continue
        if self.render_backend_base_url:
            payload = None
            urls = _resolve_render_urls(self.render_backend_base_url, video_id)
            query_attempts = [
                {"camId": video_id},
                {"cameraId": video_id},
                {"camera_id": video_id},
                {"camera": video_id},
                {"cameraName": video_id},
                {"name": video_id},
                {"videoId": video_id},
                {"video_id": video_id},
                {},
            ]
            for url in urls[:3]:
                for params in query_attempts:
                    try:
                        resp = httpx.get(url, params=params if params else None, timeout=self._http_timeout)
                        resp.raise_for_status()
                        payload = resp.json()
                        break
                    except Exception:
                        continue
                if payload is not None:
                    break
            if payload:
                by_id: Dict[str, Dict[str, Any]] = {}
                for item in _iter_render_videos(payload):
                    for frame in _collect_render_frames(item):
                        if not isinstance(frame, dict):
                            continue
                        fid = frame.get("frameId") or frame.get("frame_id") or frame.get("id")
                        if not fid:
                            candidates = _candidate_frame_ids(frame)
                            if not candidates and frame.get("blobName"):
                                blob_name = os.path.basename(str(frame["blobName"]))
                                candidates = [_strip_media_extension(blob_name)]
                            if not candidates:
                                continue
                            fid_str = candidates[0]
                        else:
                            fid_str = str(fid)
                        entry = dict(frame)
                        entry.setdefault("id", fid_str)
                        by_id[fid_str] = entry
                        for cid in _candidate_frame_ids(entry):
                            by_id.setdefault(cid, entry)
                if by_id:
                    self._aggregate_cache[video_id] = by_id
                    return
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
        for record in agg.values():
            if not isinstance(record, dict):
                continue
            if frame_id in _candidate_frame_ids(record):
                return record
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

    async def get_camera_frames(self, video_id: str) -> List[Dict[str, Any]]:
        self._load_aggregate_for_video(video_id)
        agg = self._aggregate_cache.get(video_id) or {}
        if agg:
            return [dict(item) if isinstance(item, dict) else {"id": fid}
                    for fid, item in agg.items()]
        return await self.list_keyframes(video_id)

    async def get_keyframe_from_metadata(
        self,
        video_id: str,
        frame_id: str,
        metadata: Optional[Dict[str, Any]],
    ) -> Optional[bytes]:
        if not metadata:
            return None

        candidates: List[str] = []
        keys = [
            "path",
            "filePath",
            "file_path",
            "relativePath",
            "relative_path",
            "blobName",
            "blob_path",
            "blobPath",
            "filename",
            "fileName",
            "name",
        ]
        for key in keys:
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                candidates.append(value.strip())
        paths_meta = metadata.get("paths")
        if isinstance(paths_meta, dict):
            for key in keys:
                value = paths_meta.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())

        base = self._video_base(video_id)
        frame_names = [f"{frame_id}.jpg", f"{frame_id}.jpeg", f"{frame_id}.png"]

        normalized: List[str] = []
        for candidate in candidates:
            cleaned = candidate.replace("/", os.sep).replace("\\", os.sep)
            normalized.append(cleaned)
        for fname in frame_names:
            normalized.append(os.path.join(base, fname))
            for sub in self.image_subdirs:
                normalized.append(os.path.join(base, sub, fname))

        checked: Set[str] = set()
        for candidate in normalized:
            if not candidate:
                continue
            if not os.path.isabs(candidate):
                # try relative to dataset root
                candidate = os.path.join(self.base_path, candidate)
            real_path = os.path.normpath(candidate)
            if real_path in checked:
                continue
            checked.add(real_path)
            if os.path.isfile(real_path):
                with open(real_path, "rb") as fh:
                    return fh.read()
        return None
