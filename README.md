# project_insights_v1_2

Independent second-half project providing:

- Azure endpoints to fetch keyframe metadata and keyframe image blobs
- Prompt templates (summarizer, reasoning, camera/cluster metadata generator - placeholder)
- Lightweight semantic search over keyframe metadata embeddings
- VLM (Phi-4-multimodal-instruct placeholder) RAG pipeline assembling prompts from retrieved keyframes

This project intentionally does NOT import code from `project_insights_v0`.

## Components

1. API (FastAPI)
2. Storage abstraction (Azure Blob + local mock)
3. Prompts module
4. Semantic search (in-memory cosine similarity)
5. RAG pipeline (retrieves keyframes, builds prompt for VLM)

## Quick Start

Set environment variables (either `AZURE_BLOB_CONNECTION_STRING` or legacy `azure_storage_connection_string` will be detected):
```
AZURE_BLOB_CONNECTION_STRING=... # or use SAS URL pattern
# (legacy alternative)
# azure_storage_connection_string=...
AZURE_BLOB_CONTAINER=keyframes
AZURE_METADATA_CONTAINER=metadata
PHI4_ENDPOINT=http://localhost:8001/v1/chat/completions  # placeholder
```
Install:
```
pip install -r requirements.txt
```
Run API:
```
uvicorn src.api.app:app --reload
```

## Azure Folder & Video Scoping

Storage operations are scoped by `video_id`, while RAG endpoints accept a `camera_id` (also available as `camId`).

Azure container layout (logical):
```
<container>/
  <video_id>/
    keyframes/
      <frame_id>.jpg
    keyframes_metadata/
      <frame_id>.json   # JSON must contain an `embedding` field list[float]
```
Local fallback mimics the same structure under the base path.

### Flexible Prefix & Metadata Subdirectory Support

Some deployments store all videos beneath a fixed prefix (e.g. `video-keyframes/`) and may name the image / metadata folders differently (`images`, `metadata`, etc.). The storage layer supports:

- `AZURE_KEYFRAME_PREFIX`: inserted before `<video_id>` when building blob paths.
- `AZURE_METADATA_SUBDIRS`: ordered, comma-separated list of subdirectory names to probe for metadata JSON (first match wins).

Expected image lookup now prefers `images/` (falls back to `keyframes/`). Metadata lookup tries `metadata/` first by default.

## Environment Variables

| Name | Purpose | Default |
|------|---------|---------|
| `AZURE_BLOB_CONNECTION_STRING` | Azure Blob connection string (primary) | — |
| `AZURE_STORAGE_CONNECTION_STRING` | Legacy alternate variable name | — |
| `AZURE_BLOB_CONTAINER` | Container hosting the hierarchy | `keyframes` |
| `AZURE_METADATA_CONTAINER` | Separate metadata container (rare when prefix used) | `metadata` |
| `AZURE_KEYFRAME_PREFIX` | Static path segment before `<video_id>` | (empty) |
| `AZURE_IMAGE_SUBDIRS` | Candidate per‑video image folders (searched in order) | `images,keyframes` |
| `AZURE_METADATA_SUBDIRS` | Candidate per‑video metadata folders (searched in order) | `metadata,keyframes_metadata` |
| `AZURE_KEYFRAME_VIDEO_ROOT` | Optional folder inserted between prefix and `<video_id>` | `keyframes` |
| `PHI4_ENDPOINT` | VLM chat completion endpoint | `http://localhost:8001/v1/chat/completions` |

### Your Current Azure Layout

Container: `insights1159338568`

Inside it you reported a structure:

```
insights1159338568/
  video-keyframes/
    my_video_001/
      images/
        0001.jpg
        0002.jpg
      metadata/
        0001.json
        0002.json
```

Set minimal environment (images + metadata in separate subfolders inside unified container/prefix):
```
AZURE_BLOB_CONNECTION_STRING=... (your connection string)
AZURE_BLOB_CONTAINER=insights1159338568
AZURE_KEYFRAME_PREFIX=video-keyframes
AZURE_KEYFRAME_VIDEO_ROOT=keyframes
AZURE_IMAGE_SUBDIRS=images,keyframes
AZURE_METADATA_SUBDIRS=metadata,keyframes_metadata
```

With these variables, metadata fetch attempts (for frame `0001`):
1. `video-keyframes/keyframes/my_video_001/metadata/0001.json`
2. `video-keyframes/keyframes/my_video_001/keyframes_metadata/0001.json`

Image fetch attempts:
1. `video-keyframes/keyframes/my_video_001/images/0001.jpg`
2. `video-keyframes/keyframes/my_video_001/keyframes/0001.jpg`

If your actual layout is `keyframes/my_video_001/images` & `metadata` at the container root, set:
```
AZURE_KEYFRAME_PREFIX=
AZURE_KEYFRAME_VIDEO_ROOT=keyframes
AZURE_IMAGE_SUBDIRS=images
AZURE_METADATA_SUBDIRS=metadata
```
To remove the intermediate `keyframes` folder entirely (video folder sits directly beneath the prefix/container), export `AZURE_KEYFRAME_VIDEO_ROOT=`.

### Aggregated Metadata Files

If a subfolder holds a single JSON like `metadata.json` containing all frames (either an array, a map of id->record, or wrapped in `{ "frames": [...] }`), the storage layer loads it once and serves per-frame lookups from memory. Override names with:
```
AZURE_METADATA_AGGREGATES=metadata.json,index.json,frames.json
```
The first existing file is cached per video.

### Verification Steps

1. Export env vars.
2. Start API.
3. Call `GET /keyframes/my_video_001/0001` (after adapting image folder naming) to ensure bytes returned.
4. Call `GET /metadata/my_video_001/0001` and confirm JSON includes an `embedding` list.
5. Index any additional metadata via POST `/metadata/index` if needed for search.
6. Invoke `/rag/summarize` or `/rag/reason` for downstream prompting, depending on the use case.

If a 404 occurs on metadata, confirm the JSON filename matches the frame id and that it exists in one of the subdirs specified in `AZURE_METADATA_SUBDIRS`.

## Endpoints (Video-Scoped)

| Purpose | Method & Path | Body / Params | Notes |
|---------|---------------|---------------|-------|
| Index metadata & embeddings | POST `/metadata/index` | `{ "items": [ {"video_id":"vid_1","id":"kf_001","embedding":[...],"data":{...}}, ... ] }` | Bulk insert (multiple videos allowed) |
| List metadata for a video | GET `/metadata?video_id=vid_1&limit=50&offset=0` | query params | Returns paginated slice |
| Get single metadata | GET `/metadata/vid_1/kf_001` | path | |
| Semantic search (dedicated) | POST `/search` | `{ "video_id":"vid_1","query":"person entering","top_k":5 }` | Returns ranked frames |
| Score summary | GET `/scores/{camera_id}` | path | Aggregate frame scores from Render metadata |
| Camera summary | POST `/rag/summarize` | `{ "camera_id":"cam_1" }` | Returns concise textual summary and supporting keyframes |
| Camera reasoning | POST `/rag/reason` | `{ "camera_id":"cam_1", "user_query":"..." }` | Produces structured reasoning answer |
| Fetch keyframe image | GET `/keyframes/vid_1/kf_001` | path | Returns JPEG bytes |

## Camera Pipelines
1. Index frames with embeddings: POST `/metadata/index`.
2. (Optional UI preview) Call `/search` to display candidate frames to user.
3. For dashboards, call `GET /scores/{camera_id}` to retrieve aggregated scoring data.
4. For narrative reporting, call `/rag/summarize`.
5. For deeper analysis, call `/rag/reason` with the investigation question (pass `user_query`).

### Validation & Error Responses
- Embedding list must be numeric and length >= 4 (400 returned if invalid during indexing).
- `/metadata/{id}` returns 404 if id not present.
- `/scores/{camera_id}` returns 404 when the Render backend responds with no video entries.
- `/rag/summarize` and `/rag/reason` return 404 when no keyframes are available and 400 if the downstream model rejects the inputs.

### Response Shapes (high level)
- `/rag/summarize` → `{ "camera_id": ..., "summary": "...", "keyframes": [...], "retrieval": {...}, "scoring": {...} }`
- `/rag/reason` → `{ "camera_id": ..., "user_query": "...", "reasoning": "...", "keyframes": [...], "retrieval": {...}, "scoring": {...} }`

## Tests
Run pytest:
```
pytest -q
```

## Notes
- Embeddings expected as list[float] in metadata JSON under key `embedding`.
- Local mock storage can serve files from a directory when Azure not configured.
- Replace Phi-4 HTTP call logic in `rag/pipeline.py` with actual SDK/client when available.
