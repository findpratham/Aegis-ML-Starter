from fastapi.testclient import TestClient
from backend.app.main import create_app


def test_local_api_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_MODEL_PATH", str(tmp_path / "no-model.pt"))
    app = create_app(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["database"] == "connected"
        assert client.get("/api/incidents").json() == []
        create = client.post("/api/demo/incidents", json={"scenario": "traffic_spike", "seed": 7})
        assert create.status_code == 200, create.text
        data = create.json()
        assert data["incident"]["known_scenario"] == "traffic_spike"
        assert data["incident"]["detector"] == "rules-v1"
        incident_id = data["incident"]["id"]
        assert len(client.get("/api/incidents").json()) == 1
        review = client.patch(f"/api/incidents/{incident_id}/review", json={"review_status": "reviewed"})
        assert review.status_code == 200
        assert review.json()["review_status"] == "reviewed"
        assert client.patch(f"/api/incidents/{incident_id}/review", json={"review_status": "auto-remediate"}).status_code == 422
        assert client.post("/api/demo/incidents", json={"scenario": "made_up"}).status_code == 422
        assert client.get("/api/incidents/999999").status_code == 404
