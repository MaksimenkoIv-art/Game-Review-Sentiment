"""Streamlit-приложение. С моделью общается ТОЛЬКО через HTTP API.

Запуск:  streamlit run app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "")
TIMEOUT = float(os.getenv("API_TIMEOUT", "15"))

EXAMPLES = {
    "Восторг": "Amazing game, I loved every minute of it. Best story and music I have ever seen!",
    "Смешанное": "The graphics are nice but the gameplay gets repetitive and the ending was just okay.",
    "Разочарование": "Boring and full of bugs. Complete waste of money, crashed three times in an hour.",
}
EMOJI = {"negative": "😡", "neutral": "😐", "positive": "😍"}

st.set_page_config(page_title="Тональность отзывов на игры", page_icon="🎮")


class ApiProblem(Exception):
    """Понятная пользователю ошибка обращения к API."""


def call_api(method: str, path: str, **kwargs):
    try:
        r = requests.request(
            method, f"{API_URL}{path}", auth=(API_USER, API_PASSWORD), timeout=TIMEOUT, **kwargs
        )
    except requests.exceptions.ConnectionError:
        raise ApiProblem("Сервис модели недоступен. Проверьте, что API запущен.")
    except requests.exceptions.Timeout:
        raise ApiProblem("Сервис долго не отвечает. Попробуйте ещё раз.")
    if r.ok:
        return r.json()
    try:
        msg = r.json()["error"]["message"]
    except Exception:
        msg = r.text[:200]
    prefix = {
        400: "Некорректный ввод",
        401: "Не удалось авторизоваться в API",
        413: "Слишком длинный текст",
        422: "Неверные параметры",
        503: "Модель ещё не готова",
    }.get(r.status_code, f"Ошибка сервера ({r.status_code})")
    raise ApiProblem(f"{prefix}: {msg}")


@st.cache_data(ttl=30, show_spinner=False)
def get_info():
    return call_api("GET", "/info")


st.title("🎮 Тональность отзыва на игру")
st.caption("Нейросеть определяет, негативный, нейтральный или позитивный отзыв. "
           "Модель обучена на английских комментариях Metacritic.")

# --- боковая панель: состояние сервиса ------------------------------------ #
with st.sidebar:
    st.subheader("Сервис модели")
    try:
        info = get_info()
        st.success("API доступен")
        m = info.get("model", {})
        st.write(f"Модель: **{m.get('name') or '—'}**")
        tm = m.get("test_metrics") or {}
        if tm:
            st.write(f"Accuracy: **{tm.get('accuracy', 0):.3f}**  \nMacro-F1: **{tm.get('macro_f1', 0):.3f}**")
        st.write("Классы:")
        for c in info["classes"]:
            st.write(f"- {c['title']} (оценка {c['score_range']})")
        max_chars = info["input"]["max_chars"]
    except ApiProblem as e:
        st.error(str(e))
        max_chars = 5000
    top_k = st.slider("Сколько классов показать", 1, 3, 3)

# --- ввод ------------------------------------------------------------------ #
if "text" not in st.session_state:
    st.session_state.text = ""

st.write("Примеры:")
cols = st.columns(len(EXAMPLES))
for col, (name, txt) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.text = txt

text = st.text_area("Текст отзыва (на английском)", key="text", height=160, max_chars=max_chars)
go = st.button("Определить тональность", type="primary")

# --- результат ------------------------------------------------------------- #
if go:
    if not text.strip():
        st.warning("Введите текст отзыва или выберите пример.")
    else:
        try:
            with st.spinner("Модель думает…"):
                res = call_api("POST", "/predict", params={"top_k": top_k}, json={"text": text})
        except ApiProblem as e:
            st.error(str(e))
        else:
            emoji = EMOJI.get(res["label"], "")
            st.subheader(f"{emoji} {res['label_title']}")
            st.metric("Уверенность", f"{res['confidence'] * 100:.1f}%")
            if res["recognized_terms"] == 0:
                st.warning("Модель не узнала ни одного слова (возможно, текст не на английском) — "
                           "результат ненадёжен.")
            elif res["confidence"] < 0.5:
                st.info("Уверенность невысокая — отзыв может быть смешанным.")
            for item in res["top_k"]:
                st.write(f"{item['title']}: {item['probability'] * 100:.1f}%")
                st.progress(item["probability"])
            st.caption(f"Время ответа модели: {res['elapsed_ms']} мс")
