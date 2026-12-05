"""HTTP API модели тональности отзывов на игры (FastAPI).

Запуск:  uvicorn api:app --port 8000
Конфигурация только через переменные окружения (см. .env.example).
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from preprocess import CLASSES, clean_text, to_features

log = logging.getLogger("sentiment-api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


# --------------------------------------------------------------------------- #
# Конфигурация
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    model_path: str
    vectorizer_path: str
    meta_path: str
    api_user: str
    api_password: str
    max_text_chars: int
    max_body_bytes: int


def load_settings() -> Settings:
    password = os.getenv("API_PASSWORD", "")
    if not password:
        raise RuntimeError("Не задан секрет API_PASSWORD (см. .env.example)")
    return Settings(
        model_path=os.getenv("MODEL_PATH", "models/sentiment_model.keras"),
        vectorizer_path=os.getenv("VECTORIZER_PATH", "models/tfidf_vectorizer.joblib"),
        meta_path=os.getenv("META_PATH", "models/meta.json"),
        api_user=os.getenv("API_USER", "admin"),
        api_password=password,
        max_text_chars=int(os.getenv("MAX_TEXT_CHARS", "5000")),
        max_body_bytes=int(os.getenv("MAX_BODY_BYTES", "50000")),
    )


# --------------------------------------------------------------------------- #
# Единый формат ошибок
# --------------------------------------------------------------------------- #
class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers


def error_response(status: int, code: str, message: str, headers: dict | None = None):
    return JSONResponse(
        status_code=status,
        content={"error": {"status": status, "code": code, "message": message}},
        headers=headers,
    )


# --------------------------------------------------------------------------- #
# Загрузка модели ОДИН раз при старте
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = load_settings()
    app.state.model = None
    app.state.vectorizer = None
    app.state.meta = None
    app.state.lock = threading.Lock()
    app.state.load_error = None
    s = app.state.settings
    try:
        import keras  # импорт здесь, чтобы тяжёлый TF не грузился при импорте модуля

        app.state.model = keras.models.load_model(s.model_path)
        app.state.vectorizer = joblib.load(s.vectorizer_path)
        with open(s.meta_path, encoding="utf-8") as f:
            app.state.meta = json.load(f)
        log.info("Модель загружена: %s", s.model_path)
    except Exception as exc:  # модель не готова -> 503, сервис при этом жив
        app.state.model = None
        app.state.load_error = str(exc)
        log.exception("Не удалось загрузить модель")
    yield


app = FastAPI(
    title="Game Review Sentiment API",
    description="Тональность англоязычных отзывов на игры (Metacritic): "
    "негативный / нейтральный / позитивный.",
    version="1.0.0",
    lifespan=lifespan,
)

basic = HTTPBasic(auto_error=False)


# --------------------------------------------------------------------------- #
# Зависимости: авторизация (401) и готовность модели (503)
# --------------------------------------------------------------------------- #
def require_auth(request: Request, creds: HTTPBasicCredentials | None = Depends(basic)):
    s: Settings = request.app.state.settings
    ok = creds is not None and (
        secrets.compare_digest(creds.username.encode(), s.api_user.encode())
        & secrets.compare_digest(creds.password.encode(), s.api_password.encode())
    )
    if not ok:
        raise ApiError(
            401, "unauthorized", "Нет или неверный логин/пароль",
            headers={"WWW-Authenticate": "Basic"},
        )


def require_model(request: Request):
    if request.app.state.model is None:
        raise ApiError(503, "model_not_ready", "Модель не загружена, попробуйте позже")
    return request.app.state


# --------------------------------------------------------------------------- #
# Обработчики ошибок
# --------------------------------------------------------------------------- #
@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return error_response(exc.status, exc.code, exc.message, exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    # Битое тело (не JSON / не объект) -> 400, неверные параметры -> 422
    if any(e.get("type") in ("json_invalid", "model_attributes_type") for e in errors):
        return error_response(400, "bad_request", "Тело запроса не является корректным JSON-объектом")
    parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors]
    return error_response(422, "validation_error", "; ".join(parts))


@app.exception_handler(StarletteHTTPException)
async def http_exc_handler(request: Request, exc: StarletteHTTPException):
    return error_response(exc.status_code, "http_error", str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("Внутренняя ошибка")  # трассировка только в лог сервера
    return error_response(500, "internal_error", "Внутренняя ошибка сервера")


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    limit = request.app.state.settings.max_body_bytes if hasattr(request.app.state, "settings") else None
    cl = request.headers.get("content-length")
    if limit and cl and cl.isdigit() and int(cl) > limit:
        return error_response(413, "payload_too_large", f"Тело запроса больше {limit} байт")
    return await call_next(request)


# --------------------------------------------------------------------------- #
# Схемы
# --------------------------------------------------------------------------- #
class PredictRequest(BaseModel):
    text: str = Field(..., description="Текст отзыва (английский)", examples=["Great game, loved the story!"])


class ClassProb(BaseModel):
    id: int
    name: str
    title: str
    probability: float


class PredictResponse(BaseModel):
    class_id: int
    label: str
    label_title: str
    confidence: float
    top_k: list[ClassProb]
    recognized_terms: int = Field(..., description="Сколько слов отзыва известно модели (0 = ответ ненадёжен)")
    elapsed_ms: float


class ErrorBody(BaseModel):
    status: int
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


ERR = {
    400: {"model": ErrorResponse, "description": "Битый вход (пустой текст, не JSON)"},
    401: {"model": ErrorResponse, "description": "Нет или неверный токен"},
    413: {"model": ErrorResponse, "description": "Слишком большой запрос"},
    422: {"model": ErrorResponse, "description": "Неверные параметры"},
    500: {"model": ErrorResponse, "description": "Внутренняя ошибка"},
    503: {"model": ErrorResponse, "description": "Модель не готова"},
}


# --------------------------------------------------------------------------- #
# Методы
# --------------------------------------------------------------------------- #
@app.get("/health", include_in_schema=False)
def health(request: Request):
    return {"status": "ok", "model_ready": request.app.state.model is not None}


@app.get("/info", tags=["model"], responses={503: ERR[503], 500: ERR[500]})
def info(state=Depends(require_model)):
    s: Settings = state.settings
    meta = state.meta or {}
    return {
        "task": "classification",
        "description": "Тональность отзыва на игру",
        "classes": CLASSES,
        "input": {
            "type": "text",
            "format": 'JSON {"text": "<отзыв>"}',
            "language": "en",
            "max_chars": s.max_text_chars,
            "features": int(state.model.input_shape[-1]),
        },
        "top_k_max": len(CLASSES),
        "model": {
            "framework": "keras",
            "name": meta.get("best_model"),
            "test_metrics": meta.get("test_metrics"),
        },
    }


@app.post(
    "/predict", response_model=PredictResponse, tags=["model"],
    responses={k: v for k, v in ERR.items()},
)
def predict(
    body: PredictRequest,
    top_k: int = Query(3, ge=1, le=len(CLASSES), description="Сколько лучших классов вернуть"),
    _auth=Depends(require_auth),
    state=Depends(require_model),
):
    s: Settings = state.settings
    if len(body.text) > s.max_text_chars:
        raise ApiError(413, "payload_too_large", f"Текст длиннее {s.max_text_chars} символов")
    if not clean_text(body.text):
        raise ApiError(400, "empty_text", "Текст пустой")

    t0 = time.perf_counter()
    x = to_features(state.vectorizer, [body.text])
    with state.lock:
        proba = np.asarray(state.model(x, training=False)).reshape(-1)
    order = np.argsort(proba)[::-1][:top_k]
    top = [
        ClassProb(id=int(i), name=CLASSES[i]["name"], title=CLASSES[i]["title"],
                  probability=round(float(proba[i]), 4))
        for i in order
    ]
    best = top[0]
    return PredictResponse(
        class_id=best.id, label=best.name, label_title=best.title,
        confidence=best.probability, top_k=top,
        recognized_terms=int((x > 0).sum()),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
