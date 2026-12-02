"""Воспроизводит обучение Ridge из задания 17 и сохраняет модель для приложения."""
import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from car_model import (
    CATEGORICAL,
    FEATURES,
    IMPUTED,
    encode_categories,
    fill_numbers,
    parse_numbers,
    predict_prices,
)

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=f"{DATA_URL}/cars_train.csv")
    parser.add_argument("--test", default=f"{DATA_URL}/cars_test.csv")
    args = parser.parse_args()
    raw_train = pd.read_csv(args.train)
    raw_test = pd.read_csv(args.test)
    raw_train = raw_train.drop_duplicates(
        subset=raw_train.columns.drop("selling_price")
    ).reset_index(drop=True)
    parsed = parse_numbers(raw_train)
    medians = parsed[IMPUTED].median().to_dict()
    prepared = fill_numbers(parsed, medians)
    levels = {column: sorted(prepared[column].unique().tolist()) for column in CATEGORICAL}
    encoded = encode_categories(prepared, levels)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge(max_iter=1000)),
        {"ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000, 10000]},
        cv=10,
        scoring="r2",
    )
    search.fit(encoded, raw_train["selling_price"])
    artifact = {
        "pipeline": search.best_estimator_,
        "feature_names": encoded.columns.tolist(),
        "medians": medians,
        "categories": levels,
        "metrics": {},
    }
    for split, raw in [("train", raw_train), ("test", raw_test)]:
        actual = raw["selling_price"]
        prediction, _ = predict_prices(raw, artifact)
        artifact["metrics"][split] = {
            "r2": r2_score(actual, prediction),
            "mse": mean_squared_error(actual, prediction),
            "within_10_percent": float((abs(prediction - actual) / actual <= 0.1).mean()),
            "rows": len(raw),
        }
    with (ROOT / "model.pickle").open("wb") as file:
        pickle.dump(artifact, file)
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    prepared[["max_power"]].assign(
        selling_price=raw_train["selling_price"]
    ).to_csv(data / "eda.csv", index=False)
    raw_train.loc[:4, FEATURES].to_csv(data / "example.csv", index=False)
    print(search.best_params_, artifact["metrics"])


if __name__ == "__main__":
    main()
