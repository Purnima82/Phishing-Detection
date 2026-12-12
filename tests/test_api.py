import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(trained_env, offline, monkeypatch):
    monkeypatch.setenv("PHISHGUARD_VARIANT", "live")
    monkeypatch.setenv("PHISHGUARD_ADMIN_TOKEN", "s3cret")
    monkeypatch.setenv("PHISHGUARD_BLOCK_PRIVATE", "true")
    import importlib
    import api
    importlib.reload(api)
    # no real DNS in tests: treat everything as resolving to a public address
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["variant"] == "live"


def test_scan_ok_and_schema(client):
    r = client.post("/scan", json={"url": "https://www.example.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in {"Phishing", "Suspicious", "Legitimate"}
    assert 0 <= body["risk_score"] <= 1
    assert len(body["features"]) == 30
    assert body["model"]["variant"] == "live" and body["stubbed_features"] == []


def test_scan_adds_scheme(client):
    assert client.post("/scan", json={"url": "example.com"}).json()["url"] == "https://example.com"


def test_phishy_url_scores_higher_than_clean(client, offline, monkeypatch):
    # make the 'phishy' URL look phishy on the features we can control offline
    clean = client.post("/scan", json={"url": "https://www.example.com"}).json()["risk_score"]
    phishy = client.post("/scan", json={"url": "http://secure-login-paypal-verify.example.tk/@a//b"}).json()["risk_score"]
    assert phishy > clean


@pytest.mark.parametrize("url", ["", "ftp://x.com", "http://127.0.0.1", "http://169.254.169.254", "not a url"])
def test_bad_input_rejected_with_422(client, url):
    assert client.post("/scan", json={"url": url}).status_code == 422


def test_missing_body_field(client):
    assert client.post("/scan", json={}).status_code == 422


def test_history_and_stats_updated(client):
    client.post("/scan", json={"url": "https://www.example.com"})
    assert len(client.get("/history").json()) >= 1
    assert client.get("/stats").json()["total"] >= 1


def test_clear_history_requires_token(client):
    assert client.delete("/history").status_code == 403
    assert client.delete("/history", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.delete("/history", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_model_info(client):
    j = client.get("/model-info").json()
    assert len(j["features"]) == 16 and "accuracy" in j["metrics"]


def test_unexpected_error_is_not_leaked(client, monkeypatch):
    monkeypatch.setattr(client.app.state.predictor, "scan", lambda u: 1 / 0)
    r = client.post("/scan", json={"url": "https://example.com"})
    assert r.status_code == 500 and "division" not in r.text
