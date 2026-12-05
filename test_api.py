import pytest

from conftest import AUTH


def assert_error(r, status):
    assert r.status_code == status
    body = r.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"status", "code", "message"}
    assert body["error"]["status"] == status
    assert "Traceback" not in r.text


def test_info(client):
    r = client.get("/info")
    assert r.status_code == 200
    j = r.json()
    assert [c["name"] for c in j["classes"]] == ["negative", "neutral", "positive"]
    assert j["input"]["features"] == 200 and j["input"]["max_chars"] == 500


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "great amazing masterpiece loved it"}, auth=AUTH)
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in {"negative", "neutral", "positive"}
    assert len(j["top_k"]) == 3
    assert abs(sum(i["probability"] for i in j["top_k"]) - 1) < 0.01
    assert j["confidence"] == j["top_k"][0]["probability"]
    assert j["recognized_terms"] > 0


def test_predict_learns_obvious(client):
    r = client.post("/predict", json={"text": "terrible awful broken garbage crashes"}, auth=AUTH)
    assert r.json()["label"] == "negative"


def test_top_k(client):
    r = client.post("/predict?top_k=1", json={"text": "great game"}, auth=AUTH)
    assert r.status_code == 200 and len(r.json()["top_k"]) == 1


@pytest.mark.parametrize("auth", [None, ("tester", "wrong"), ("nobody", "secret")])
def test_401(client, auth):
    r = client.post("/predict", json={"text": "great"}, auth=auth)
    assert_error(r, 401)
    assert r.headers["www-authenticate"] == "Basic"


def test_401_beats_validation(client):
    assert_error(client.post("/predict", json={}), 401)


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_400_empty_text(client, text):
    assert_error(client.post("/predict", json={"text": text}, auth=AUTH), 400)


def test_400_broken_json(client):
    r = client.post("/predict", content="{not json", headers={"content-type": "application/json"}, auth=AUTH)
    assert_error(r, 400)


def test_400_json_not_object(client):
    r = client.post("/predict", json=["a", "b"], auth=AUTH)
    assert_error(r, 400)


@pytest.mark.parametrize("params", ["top_k=0", "top_k=4", "top_k=abc"])
def test_422_bad_params(client, params):
    assert_error(client.post(f"/predict?{params}", json={"text": "great"}, auth=AUTH), 422)


def test_422_missing_field(client):
    assert_error(client.post("/predict", json={"txt": "great"}, auth=AUTH), 422)


def test_422_wrong_type(client):
    assert_error(client.post("/predict", json={"text": 123}, auth=AUTH), 422)


def test_413_long_text(client):
    assert_error(client.post("/predict", json={"text": "a " * 400}, auth=AUTH), 413)


def test_413_body_size(client):
    assert_error(client.post("/predict", json={"text": "a" * 6000}, auth=AUTH), 413)


def test_503_model_not_ready(client_no_model):
    assert client_no_model.get("/health").json() == {"status": "ok", "model_ready": False}
    assert_error(client_no_model.get("/info"), 503)
    assert_error(client_no_model.post("/predict", json={"text": "great"}, auth=AUTH), 503)


def test_500_hidden_details(client, monkeypatch):
    import api

    def boom(*a, **k):
        raise ValueError("secret internal detail")

    monkeypatch.setattr(api, "to_features", boom)
    r = client.post("/predict", json={"text": "great"}, auth=AUTH)
    assert_error(r, 500)
    assert "secret internal detail" not in r.text


def test_404_same_format(client):
    assert_error(client.get("/nope"), 404)


def test_docs_available(client):
    assert client.get("/docs").status_code == 200
