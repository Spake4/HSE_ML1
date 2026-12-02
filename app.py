import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from car_model import predict_prices

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "data" / "eda.csv")


def show_prediction(artifact):
    uploaded = st.file_uploader("Загрузите CSV с характеристиками автомобилей", type="csv")
    st.download_button(
        "Скачать пример CSV", (ROOT / "data" / "example.csv").read_bytes(),
        "example.csv", "text/csv",
    )
    if uploaded is None:
        return
    try:
        cars = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
        cars.columns = cars.columns.str.strip()
        prices, filled = predict_prices(cars, artifact)
    except ValueError as error:
        st.error(f"Проверьте CSV. {error}")
        return
    if filled.any():
        st.info(f"Пропуски в {filled.sum()} строках заполнены медианами трейна.")
    if (prices < 0).any():
        st.warning("Для части автомобилей модель выдала отрицательные цены.")
    result = cars.assign(predicted_price=prices.round(2))
    st.dataframe(result, hide_index=True)
    st.download_button(
        "Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
        "predictions.csv", "text/csv",
    )


def show_eda():
    cars = load_eda()
    histogram = alt.Chart(cars).mark_bar(color="#0B725C").encode(
        x=alt.X("selling_price:Q", bin=alt.Bin(maxbins=32), title="Цена"),
        y=alt.Y("count():Q", title="Число автомобилей"),
    ).properties(title="Распределение цен")
    points = alt.Chart(cars.sample(n=min(2000, len(cars)), random_state=42)).mark_circle(
        color="#0B725C", opacity=0.35,
    ).encode(
        x=alt.X("max_power:Q", title="Мощность, bhp"),
        y=alt.Y("selling_price:Q", title="Цена"),
    ).properties(title="Мощность и цена")
    left, right = st.columns(2)
    with alt.data_transformers.enable("default", max_rows=None):
        left.altair_chart(histogram)
        right.altair_chart(points)
    st.caption("Тренировочная выборка. Для графика мощности показаны 2 000 случайных строк.")


def show_weights(artifact):
    ridge = artifact["pipeline"].named_steps["ridge"]
    weights = pd.DataFrame({"feature": artifact["feature_names"], "weight": ridge.coef_})
    order = weights["weight"].abs().sort_values(ascending=False).index
    chart = alt.Chart(weights).mark_bar().encode(
        x=alt.X("weight:Q", title="Коэффициент"),
        y=alt.Y("feature:N", sort=weights.loc[order, "feature"].tolist(), title=None),
        color=alt.condition("datum.weight >= 0", alt.value("#0B725C"), alt.value("#B45538")),
        tooltip=[
            alt.Tooltip("feature:N", title="Признак"),
            alt.Tooltip("weight:Q", title="Коэффициент", format=",.0f"),
        ],
    ).properties(height=420)
    st.altair_chart(chart)
    st.caption("Веса Ridge относятся к стандартизованным признакам.")


st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
st.title("Оценка стоимости автомобиля")
artifact = load_model()
prediction, eda, weights = st.tabs(["Прогноз", "Анализ данных", "Коэффициенты Ridge"])
with prediction:
    show_prediction(artifact)
with eda:
    show_eda()
with weights:
    show_weights(artifact)
