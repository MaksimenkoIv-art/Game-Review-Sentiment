# Тональность отзывов на игры

ML-сервис: нейросеть определяет тональность англоязычного отзыва на видеоигру — **негативный / нейтральный / позитивный**. Модель доступна по HTTP API (FastAPI), пользователь работает через веб-приложение (Streamlit), которое общается с моделью только через API.

Основа — лабораторная работа №2 (Keras, TF-IDF + полносвязные сети), расширенная до 3 классов.

## Данные

- **Источник:** комментарии пользователей Metacritic, файл `metacritic_game_user_comments.csv` — ссылка: `<ВСТАВИТЬ ССЫЛКУ НА ДАТАСЕТ>`.
- **Тип:** текст, **283 983** отзыва в исходном файле (колонки: Title, Platform, Userscore, Comment, Username).
- **Классы** (по пользовательской оценке 0–10):

| Класс | Оценка | Число отзывов в обучающей выборке |
|---|---|---|
| negative (негативный) | 0–4 | `<из вывода train.ipynb, раздел 2>` |
| neutral (нейтральный) | 5–7 | `<…>` |
| positive (позитивный) | 8–10 | `<…>` |

Для обучения берётся случайная выборка 30 000 отзывов (`SAMPLE_SIZE`), разбиение 64 / 16 / 20 % (train / valid / test) со стратификацией. Те же числа сохраняются в `models/meta.json`.

## Модель

- Признаки: TF-IDF, 1000 слов, английские стоп-слова убраны. Словарь строится только по train.
- Нейросеть (Keras): сравнивались три варианта (32 / 128-64 / 128-64 с Dropout), выход — softmax на 3 класса, веса классов для дисбаланса, EarlyStopping.
- Лучшая модель выбирается по macro-F1 на тесте. Метрики и матрица ошибок — в `train.ipynb`.
- Результаты на тесте: accuracy `<…>`, macro-F1 `<…>` (подставить из ноутбука).
- Ограничения: модель понимает только английский; в TF-IDF нет порядка слов, поэтому ирония и отрицания даются плохо; нейтральный класс самый трудный.

## Структура репозитория

```
train.ipynb          обучение модели, метрики, сохранение артефактов
preprocess.py        классы и предобработка текста (общая для обучения и API)
api.py               FastAPI-сервис
app.py               Streamlit-приложение
tests/               автотесты API
models/              чекпоинт (создаётся ноутбуком, в git не хранится)
Dockerfile.api, Dockerfile.app, docker-compose.yml, .env.example
```

## Быстрый старт

### 1. Обучить модель
```bash
pip install -r requirements-dev.txt
# положить CSV в data/metacritic_game_user_comments.csv, затем:
jupyter notebook train.ipynb      # Run All
```
Появятся `models/sentiment_model.keras`, `models/tfidf_vectorizer.joblib`, `models/meta.json`.

### 2a. Запуск через Docker
```bash
cp .env.example .env              # задайте API_PASSWORD
docker compose up --build
```
API: http://localhost:8000 (Swagger: `/docs`), приложение: http://localhost:8501.
Папка `models/` монтируется в контейнер как volume, в образ модель не попадает.

### 2b. Запуск без Docker
```bash
export API_USER=admin API_PASSWORD=secret
python api.py                                        # http://localhost:8000
API_URL=http://localhost:8000 streamlit run app.py   # http://localhost:8501
```

## Конфигурация (переменные окружения)

| Переменная | По умолчанию | Описание |
|---|---|---|
| `API_PASSWORD` | — (обязательна) | секрет для Basic Auth; без неё API не стартует |
| `API_USER` | `admin` | логин |
| `PORT` | `8000` | порт API |
| `MODEL_PATH` | `models/sentiment_model.keras` | путь к модели |
| `VECTORIZER_PATH` | `models/tfidf_vectorizer.joblib` | путь к TF-IDF |
| `META_PATH` | `models/meta.json` | метаданные модели |
| `MAX_TEXT_CHARS` | `5000` | лимит длины текста (иначе 413) |
| `MAX_BODY_BYTES` | `50000` | лимит тела запроса (иначе 413) |

Приложению нужны `API_URL`, `API_USER`, `API_PASSWORD`.

## API

Модель загружается один раз при старте. Предобработка — `preprocess.to_features`, та же функция, что в ноутбуке. Интерактивная документация: `/docs`.

### `GET /info` — без авторизации
```bash
curl http://localhost:8000/info
```
Возвращает классы, формат и размер входа (1000 признаков, максимум символов) и метрики модели.

### `POST /predict` — Basic Auth
```bash
curl -u admin:secret -X POST "http://localhost:8000/predict?top_k=2" \
  -H "Content-Type: application/json" \
  -d '{"text": "Amazing game, I loved every minute of it!"}'
```
```json
{
  "class_id": 2, "label": "positive", "label_title": "Позитивный", "confidence": 0.95,
  "top_k": [{"id": 2, "name": "positive", "title": "Позитивный", "probability": 0.95},
            {"id": 1, "name": "neutral", "title": "Нейтральный", "probability": 0.02}],
  "recognized_terms": 4, "elapsed_ms": 35.0
}
```
`top_k` — от 1 до 3 (по умолчанию 3). `recognized_terms = 0` значит, что модель не знает ни одного слова (например, текст не на английском), ответ ненадёжен.

### Ошибки

Единый формат, без трассировок (они пишутся только в лог сервера):
```json
{"error": {"status": 401, "code": "unauthorized", "message": "Нет или неверный логин/пароль"}}
```

| Код | Когда |
|---|---|
| 400 | пустой текст, тело не JSON-объект |
| 401 | нет или неверный логин/пароль |
| 413 | текст длиннее `MAX_TEXT_CHARS` или тело больше `MAX_BODY_BYTES` |
| 422 | неверные параметры (`top_k` вне 1–3, нет поля `text`, не строка) |
| 500 | внутренняя ошибка |
| 503 | модель не загружена |

Есть также `GET /health` для проверки живости (используется в docker healthcheck).

## Приложение

Streamlit: поле для текста, три примера отзывов, кнопка «Определить тональность». Показывает класс, уверенность и вероятности по классам. Обрабатывает пустой ввод, индикатор загрузки, ошибки API (недоступен, 401, 413, 503 и др.), предупреждает о низкой уверенности и о тексте не на английском.

## Тесты
```bash
pytest -q tests
```
Тесты обучают крошечную модель на искусственных данных и проверяют `/info`, `/predict` и все коды ошибок.
