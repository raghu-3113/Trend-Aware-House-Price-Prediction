import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from train_model import split_data
from valuation import DATA, FEATURES, MODEL, Valuation, load_data, projection


@pytest.fixture(scope="module")
def model():
    return Valuation.read()


def test_export_matches_refit_and_report(model):
    train, test, target, observed = split_data()
    assert set(train.index).isdisjoint(test.index)
    fitted = LinearRegression().fit(train, target)
    predicted = model.predict(test)
    np.testing.assert_allclose(predicted, fitted.predict(test), atol=1e-5)
    np.testing.assert_allclose(model.means, train.mean())
    np.testing.assert_allclose(list(model.bounds.values()), train.agg(["min", "max"]).T)
    report = model.report
    assert len(train) == report["training"]
    assert len(test) == report["test"]
    assert report["mae"] == pytest.approx(mean_absolute_error(observed, predicted))
    assert report["rmse"] == pytest.approx(root_mean_squared_error(observed, predicted))
    assert report["r2"] == pytest.approx(r2_score(observed, predicted))
    assert report["p90_absolute_error"] == pytest.approx(
        np.quantile(abs(observed - predicted), 0.9)
    )


def test_additivity_and_batch_adjustment(model):
    frame = load_data()[FEATURES]
    center, values = model.explain(frame)
    base = model.predict(frame)
    assert (base > 0).all()
    np.testing.assert_allclose(center + values.sum(axis=1), base)
    np.testing.assert_allclose(model.predict(frame, -10), base * 0.9)
    np.testing.assert_allclose(model.predict(frame, 20), base * 1.2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("area", 0),
        ("bathrooms", 5),
        ("house_age", -1),
        ("bedrooms", 2.5),
        ("demand_index", np.nan),
        ("area", np.inf),
    ],
)
def test_reject_unsupported_properties(model, field, value):
    frame = load_data()[FEATURES].head(1).assign(**{field: value})
    with pytest.raises(ValueError):
        model.predict(frame)


def test_reject_feature_order_and_invalid_adjustment(model):
    frame = load_data()[FEATURES].head(1)
    with pytest.raises(ValueError):
        model.predict(frame[FEATURES[::-1]])
    with pytest.raises(ValueError):
        model.predict(frame, 21)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "future", "negative", "null", "text"])
def test_bad_dataset(tmp_path, bad):
    data = pd.read_csv(DATA, nrows=2)
    if bad == "missing":
        data = data.drop(columns="area")
    elif bad == "duplicate":
        data.iloc[1] = data.iloc[0]
    elif bad == "future":
        data["year_built"] = 2050
    elif bad == "negative":
        data["price"] = -1
    elif bad == "null":
        data["location_score"] = np.nan
    else:
        data["area"] = "invalid"
    path = tmp_path / "bad.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_data(path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset", "different"),
        ("report", dict(json.loads(MODEL.read_text())["report"], r2=float("nan"))),
        ("version", 2),
        ("weights", [1]),
        ("features", FEATURES[::-1]),
    ],
)
def test_bad_artifact(tmp_path, key, value):
    artifact = json.loads(MODEL.read_text())
    artifact[key] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        Valuation.read(path)


def test_growth():
    np.testing.assert_allclose(projection(100, -10, 2).Value, [100, 90, 81])
    np.testing.assert_allclose(projection(100, 0, 1).Value, [100, 100])
    with pytest.raises(ValueError):
        projection(100, 30, 0)
