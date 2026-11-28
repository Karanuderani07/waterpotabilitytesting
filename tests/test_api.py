import pytest
from fastapi.testclient import TestClient

from potability import predict
from potability.api import app


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv("POTABILITY_MODEL_DIR", str(trained_dir))
    predict.load.cache_clear()
    yield TestClient(app)
    predict.load.cache_clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_ok_with_missing_fields(client):
    r = client.post("/predict", json={"ph": 7.1, "Turbidity": 3.9, "Hardness": 190})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["potable_probability"] <= 1
    assert body["trained_on_synthetic_data"] is True


def test_predict_flags_guideline_violation(client):
    r = client.post("/predict", json={"ph": 4.0})
    assert any("pH" in f for f in r.json()["guideline_flags"])


def test_rejects_impossible_values(client):
    assert client.post("/predict", json={"ph": 25}).status_code == 422


def test_rejects_empty_payload(client):
    assert client.post("/predict", json={}).status_code == 422
