"""Benchmark regressors and export a transparent, versioned linear estimator."""

import json

import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from valuation import DATA, FEATURES, MODEL, REFERENCE_YEAR, fingerprint, load_data

SEED = 42


def split_data():
    data = load_data()
    return train_test_split(data[FEATURES], data.price, test_size=0.2, random_state=SEED)


def train() -> dict:
    x_train, x_test, y_train, y_test = split_data()
    candidates = {
        "Median": DummyRegressor(strategy="median"),
        "Random forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        "Linear regression": LinearRegression(),
    }
    folds = KFold(5, shuffle=True, random_state=SEED)
    scores = {}
    for name, candidate in candidates.items():
        errors = -cross_val_score(
            candidate, x_train, y_train, cv=folds, scoring="neg_mean_absolute_error"
        )
        scores[name] = {"mean": float(errors.mean()), "std": float(errors.std())}

    winner = min(scores, key=lambda name: scores[name]["mean"])
    model = candidates[winner]
    if not isinstance(model, LinearRegression):
        raise RuntimeError(
            f"{winner} won. Review model format and explanation before publishing."
        )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    report = {
        "training": len(x_train),
        "test": len(x_test),
        "cv_mae": scores,
        "selected": winner,
        "mae": mean_absolute_error(y_test, predicted),
        "rmse": root_mean_squared_error(y_test, predicted),
        "r2": r2_score(y_test, predicted),
        "p90_absolute_error": float(np.quantile(abs(y_test - predicted), 0.9)),
    }
    return {
        "version": 1,
        "sklearn": sklearn.__version__,
        "seed": SEED,
        "year": REFERENCE_YEAR,
        "dataset": fingerprint(DATA),
        "features": FEATURES,
        "means": x_train.mean().tolist(),
        "bounds": x_train.agg(["min", "max"]).T.values.tolist(),
        "weights": model.coef_.tolist(),
        "intercept": float(model.intercept_),
        "report": report,
    }


if __name__ == "__main__":
    artifact = train()
    MODEL.parent.mkdir(exist_ok=True)
    temp = MODEL.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(MODEL)
    print(json.dumps(artifact["report"], indent=2))
