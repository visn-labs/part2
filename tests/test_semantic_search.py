from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)

def test_vector_index_basic_video_scoped():
    # index metadata with video_id
    payload = {"items": [
        {"video_id": "vid_test", "id": "kf_a", "embedding": [1.0]*16, "data": {"description": "A frame"}},
        {"video_id": "vid_test", "id": "kf_b", "embedding": [0.0]*16, "data": {"description": "Blank"}}
    ]}
    r = client.post("/metadata/index", json=payload)
    assert r.status_code == 200
    # search within video
    r2 = client.post("/search", json={"video_id": "vid_test", "query": "anything", "top_k": 2})
    assert r2.status_code == 200
    body = r2.json()
    assert body["results"]
