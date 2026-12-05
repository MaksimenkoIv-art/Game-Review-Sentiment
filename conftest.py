import json
import os
import sys

import joblib
import keras
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_fake_csv import make  # noqa: E402
from preprocess import CLASSES, score_to_class, to_features  # noqa: E402

AUTH = ("tester", "secret")


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Обучаем крошечную модель на искусственных данных, чтобы тесты шли без реальных данных."""
    d = tmp_path_factory.mktemp("models")
    df = make(1200)
    y = df["Userscore"].map(score_to_class).values
    vec = TfidfVectorizer(max_features=200, dtype=np.float32).fit(df["Comment"])
    X = to_features(vec, df["Comment"])
    m = keras.Sequential([keras.Input(shape=(X.shape[1],)),
                          keras.layers.Dense(16, activation="relu"),
                          keras.layers.Dense(3, activation="softmax")])
    m.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    m.fit(X, y, epochs=5, verbose=0)
    m.save(d / "sentiment_model.keras")
    joblib.dump(vec, d / "tfidf_vectorizer.joblib")
    (d / "meta.json").write_text(json.dumps(
        {"best_model": "test", "classes": CLASSES, "test_metrics": {"accuracy": 1.0, "macro_f1": 1.0}}))
    return d


def _env(monkeypatch, model_dir, **extra):
    monkeypatch.setenv("MODEL_PATH", str(model_dir / "sentiment_model.keras"))
    monkeypatch.setenv("VECTORIZER_PATH", str(model_dir / "tfidf_vectorizer.joblib"))
    monkeypatch.setenv("META_PATH", str(model_dir / "meta.json"))
    monkeypatch.setenv("API_USER", AUTH[0])
    monkeypatch.setenv("API_PASSWORD", AUTH[1])
    monkeypatch.setenv("MAX_TEXT_CHARS", "500")
    monkeypatch.setenv("MAX_BODY_BYTES", "5000")
    for k, v in extra.items():
        monkeypatch.setenv(k, v)


@pytest.fixture()
def client(monkeypatch, model_dir):
    _env(monkeypatch, model_dir)
    import api

    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture()
def client_no_model(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path, MODEL_PATH=str(tmp_path / "missing.keras"))
    import api

    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c
