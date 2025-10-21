from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)

def test_index_and_get_metadata_video():
    payload = {
        "items": [
            {"video_id": "vid_meta", "id": "kf_test", "embedding": [0.1]*16, "data": {"description": "A test frame"}}
        ]
    }
    r = client.post("/metadata/index", json=payload)
    assert r.status_code == 200
    r2 = client.get("/metadata/vid_meta/kf_test")
    assert r2.status_code == 200
    body = r2.json()
    assert body["id"] == "kf_test"
