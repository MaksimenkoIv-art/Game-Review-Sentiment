"""Общая предобработка текста и описание классов.

Этот модуль импортируют И ноутбук обучения (train.ipynb), И API (api.py),
поэтому на обучении и на сервере текст обрабатывается одинаково.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# Классы тональности по пользовательской оценке Metacritic (0-10).
CLASSES = [
    {"id": 0, "name": "negative", "title": "Негативный", "score_range": "0-4"},
    {"id": 1, "name": "neutral", "title": "Нейтральный", "score_range": "5-7"},
    {"id": 2, "name": "positive", "title": "Позитивный", "score_range": "8-10"},
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")


def score_to_class(score: float) -> int:
    """Оценка 0-10 -> id класса."""
    if score <= 4:
        return 0
    if score <= 7:
        return 1
    return 2


def clean_text(text: object) -> str:
    """Очистка одного текста: убираем ссылки и лишние пробелы."""
    if not isinstance(text, str):
        return ""
    text = _URL_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def to_features(vectorizer, texts: Iterable[str]) -> np.ndarray:
    """Список текстов -> матрица признаков TF-IDF (float32), как на обучении."""
    cleaned = [clean_text(t) for t in texts]
    return vectorizer.transform(cleaned).astype(np.float32).toarray()
