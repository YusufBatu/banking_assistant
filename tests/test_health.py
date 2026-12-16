from fastapi.testclient import TestClient
from unittest.mock import patch

from app.main import app


def test_health_endpoint(tmp_path):
    with (
        patch("app.main.settings.data_raw_dir", tmp_path / "raw"),
        patch("app.main.settings.data_processed_dir", tmp_path / "processed"),
        patch("app.main.settings.chroma_db_dir", tmp_path / "db"),
    ):
        with TestClient(app) as client:
            response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
