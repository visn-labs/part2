from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)

class DummyStorage:
    async def get_keyframe(self, video_id: str, frame_id: str):
        return b"fakejpegdata"
    async def get_metadata(self, video_id: str, frame_id: str):
        return {"id": frame_id, "description": f"Frame {frame_id}"}
    async def list_keyframes(self, video_id: str):
        return [
            {"id": "kf_a", "score": 30.0, "timestamp": 1.0, "description": "Frame kf_a"},
            {"id": "kf_b", "score": 10.0, "timestamp": 2.0, "description": "Frame kf_b"},
        ]


def test_rag_summarize_camera(monkeypatch):
    from src.api import dependencies
    dependencies.get_storage.cache_clear()  # type: ignore
    monkeypatch.setattr(dependencies, "get_storage", lambda: DummyStorage())

    from src.rag import pipeline as rag_pipeline_mod

    async def fake_model(self, messages):
        return "summary response from model"

    monkeypatch.setattr(rag_pipeline_mod.RagPipeline, "_call_model", fake_model)

    resp = client.post("/rag/summarize", json={"camera_id": "cam_live"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["camera_id"] == "cam_live"
    assert body["retrieval"]["selected"][0]["id"] == "kf_a"  # highest score chosen
    assert "summary response" in body["summary"].lower()
    assert body["scoring"]["scored_frames"] >= 1


def test_rag_reason_camera(monkeypatch):
    from src.api import dependencies
    dependencies.get_storage.cache_clear()  # type: ignore
    monkeypatch.setattr(dependencies, "get_storage", lambda: DummyStorage())

    from src.rag import pipeline as rag_pipeline_mod

    async def fake_model(self, messages):  # pragma: no cover - simple stub
        return "reasoned outcome"

    monkeypatch.setattr(rag_pipeline_mod.RagPipeline, "_call_model", fake_model)

    resp = client.post(
        "/rag/reason",
        json={"camera_id": "cam_live", "user_query": "Why is there activity?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_query"] == "Why is there activity?"
    assert body["retrieval"]["selected"][0]["id"] == "kf_a"
    assert body["retrieval"]["strategy"] in {"azure-score-top", "semantic-search"}
    assert "reasoned outcome" in body["reasoning"].lower()
    assert body["scoring"]["scored_frames"] >= 1