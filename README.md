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

Set the minimal environment variables:
```
AZURE_BLOB_CONNECTION_STRING=...   # required for Azure Blob access
AZURE_BLOB_CONTAINER=keyframes      # container that holds keyframes + metadata
AZURE_PHI_ENDPOINT=https://<your-azure-ai-domain>/models/chat/completions?api-version=2024-05-01-preview
AZURE_PHI_API_KEY=your-azure-phi-key
RENDER_BACKEND_BASE_URL=https://insights-backend-p32b.onrender.com/api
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

## Environment Variables

Only five variables remain in use:

| Name | Purpose | Default |
|------|---------|---------|
| `AZURE_BLOB_CONNECTION_STRING` | Azure Blob connection string | — |
| `AZURE_BLOB_CONTAINER` | Container hosting keyframes + metadata | `keyframes` |
| `AZURE_PHI_ENDPOINT` | Azure-hosted Phi-4 chat completions endpoint | — |
| `AZURE_PHI_API_KEY` | API key for the Phi endpoint | — |
| `RENDER_BACKEND_BASE_URL` | Render metadata API base (optional but recommended) | — |

### Azure Layout Expectations

The storage layer assumes the container follows the layout below:

```
<container>/
  <video_id>/
    images/
      <frame_id>.jpg
    metadata/
      <frame_id>.json   # JSON must contain an `embedding: list[float]`
```

`AzureKeyframeStorage` searches `images/` for JPEG keyframes and `metadata/` (falling back to `keyframes_metadata/`) for metadata JSON. Custom layouts now require code changes rather than environment overrides.

### Verification Steps

1. Export env vars.
2. Start API.
3. Call `GET /keyframes/my_video_001/0001` (after adapting image folder naming) to ensure bytes returned.
4. Call `GET /metadata/my_video_001/0001` and confirm JSON includes an `embedding` list.
5. Index any additional metadata via POST `/metadata/index` if needed for search.
6. Invoke `/rag/summarize` or `/rag/reason` for downstream prompting, depending on the use case.

If a 404 occurs on metadata, confirm the JSON filename matches the frame id and that the file lives under the expected `metadata/` folder for that video.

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
