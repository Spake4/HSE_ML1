"""Подготовка признаков для Ridge в формате исходных CSV из задания."""
import numpy as np
import pandas as pd

NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORICAL = ["fuel", "seller_type", "transmission", "owner", "seats"]
FEATURES = NUMERIC + CATEGORICAL
UNIT_COLUMNS = ["mileage", "engine", "max_power"]
IMPUTED = UNIT_COLUMNS + ["seats"]


def parse_numbers(frame):
    result = frame.loc[:, FEATURES].copy()
    for column in UNIT_COLUMNS:
        tokens = result[column].astype("string").str.strip().str.split().str[0]
        result[column] = pd.to_numeric(tokens, errors="coerce").astype(float)
    for column in ["year", "km_driven", "seats"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
    return result.replace([np.inf, -np.inf], np.nan)


def fill_numbers(frame, medians):
    result = frame.fillna(medians)
    return result.astype({"engine": int, "seats": int})


def encode_categories(frame, levels):
    prepared = frame.copy()
    for column, categories in levels.items():
        prepared[column] = pd.Categorical(prepared[column], categories=categories)
    return pd.get_dummies(prepared, columns=CATEGORICAL, drop_first=True, dtype=int)


def predict_prices(frame, artifact):
    if frame.empty:
        raise ValueError("В CSV нет строк с данными.")
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError(f"В CSV не хватает столбцов: {', '.join(missing)}.")

    parsed = parse_numbers(frame)
    for column in ["year", "km_driven"]:
        invalid = parsed[column].isna() | (parsed[column] < 0)
        if invalid.any():
            raise ValueError(f"Проверьте {column}: некорректных значений — {invalid.sum()}.")
    invalid_seats = frame["seats"].notna() & (
        parsed["seats"].isna() | (parsed["seats"] % 1 != 0)
    )
    if invalid_seats.any():
        raise ValueError("Столбец seats должен содержать целые числа или пропуски.")

    prepared = fill_numbers(parsed, artifact["medians"])
    for column, levels in artifact["categories"].items():
        if column != "seats":
            prepared[column] = prepared[column].astype("string").str.strip()
        invalid = ~prepared[column].isin(levels)
        if invalid.any():
            examples = prepared.loc[invalid, column].fillna("(пропуск)").unique()[:3]
            allowed = ", ".join(map(str, levels))
            raise ValueError(
                f"Проверьте {column}: {', '.join(map(str, examples))}. "
                f"Допустимые значения: {allowed}."
            )

    encoded = encode_categories(prepared, artifact["categories"])
    encoded = encoded.loc[:, artifact["feature_names"]]
    return artifact["pipeline"].predict(encoded), parsed[IMPUTED].isna().any(axis=1)
