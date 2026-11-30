from fastapi.testclient import TestClient

from app.core.settings import Settings
from app.main import create_app


def test_health_reports_role_and_version(tmp_path) -> None:
    response = TestClient(create_app(Settings(data_dir=tmp_path))).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["role"] in {"edge", "cloud", "all"}
