import pytest

from src.storage.azure_client import AzureKeyframeStorage


@pytest.mark.asyncio
async def test_render_metadata_fallback(monkeypatch):
    """Ensure metadata falls back to Render API when Azure blobs are missing."""

    payload = {
        "videos": [
            {
                "images": {
                    "keyFrames": [
                        {"frameId": "kf_101", "score": 0.75, "timestamp": 12.5},
                        {"frameId": "kf_102", "score": 0.5, "timestamp": 18.0},
                    ]
                }
            }
        ]
    }

    class DummyResponse:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class DummyAsyncClient:
        def __init__(self, *args, **kwargs):
            self.last_request = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def get(self, url, params=None):
            self.last_request = (url, params)
            return DummyResponse(payload)

    monkeypatch.setattr("src.storage.azure_client.BlobServiceClient", None)
    monkeypatch.setattr("src.storage.azure_client.httpx.AsyncClient", DummyAsyncClient)

    storage = AzureKeyframeStorage(
        blob_client=None,
        keyframe_container="ignored",
        metadata_container="ignored",
        render_backend_base_url="https://insights-backend-p32b.onrender.com/api",
    )

    frames = await storage.list_keyframes("cam-001")
    assert len(frames) == 2
    assert {frame["id"] for frame in frames} == {"kf_101", "kf_102"}

    meta = await storage.get_metadata("cam-001", "kf_101")
    assert meta
    assert meta["id"] == "kf_101"
    assert meta.get("score") == 0.75
