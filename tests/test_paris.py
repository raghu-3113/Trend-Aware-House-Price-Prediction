import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from paris import SNAPSHOT, estimate
from paris.build import assess, clean, fit, forecast, radius, read_year, window
from valuation import ROOT


def test_skip_bundled_transactions_before_filtering():
    raw = pd.DataFrame(
        {
            "id_mutation": ["one", "two", "two", "three", "four", "five"],
            "nature_mutation": "Vente",
            "date_mutation": "2023-03-19",
            "code_commune": 75111,
            "type_local": [
                "Appartement",
                "Appartement",
                "Dépendance",
                "Appartement",
                "Maison",
                "Appartement",
            ],
            "surface_reelle_bati": [25, 40, 0, 10, 45, 50],
            "nombre_pieces_principales": 2,
            "valeur_fonciere": [250000, 300000, 300000, 100000, 500000, 1],
        }
    )
    sales = clean(raw, 2023)
    assert sales.rate.to_list() == [10000]
    assert set(sales.columns) == {"date", "district", "area", "price", "rate", "band"}
    with pytest.raises(ValueError, match="sale dates"):
        clean(raw, 2022)


def test_hash_check_precedes_parsing(tmp_path):
    (tmp_path / "2025.csv.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive changed"):
        read_year(2025, tmp_path)


def test_local_fallback_and_conformal_rank():
    sample = pd.DataFrame(
        {"district": 1, "band": [1] * 25 + [2] * 2, "rate": list(range(25)) + [100, 200]}
    )
    rates = fit(sample)
    assert rates.loc[1, 1] == 12 and rates.loc[1, 2] == 13
    assert radius(np.arange(1, 21)) == 19
    with pytest.raises(ValueError):
        radius(np.arange(5))


def test_holdout_excluded_from_fit_and_calibration():
    rows = []
    for date in ["2023-02-10", "2024-06-30", "2024-07-01", "2025-01-01"]:
        for d in [1, 2]:
            for _ in range(10):
                rows.append([pd.Timestamp(date), d, 1, 40, d * 5000, d * 200000])
    data = pd.DataFrame(rows, columns=["date", "district", "band", "area", "rate", "price"])
    report = assess(data)
    assert report["mae"] == 0 and report["unseen_mae"] == 200000
    assert report["train"] == 40 and report["calibration"] == 20 and report["sales"] == 20
    data.loc[data.date.dt.year == 2025, ["price", "rate"]] *= 2
    assert window(data, 2024)[2]["radius"] == 0
    assert assess(data)["coverage"] == 0


def test_forecasts_are_chronological():
    quarters = pd.period_range("2021Q1", "2025Q4", freq="Q")
    series = pd.Series(np.arange(20, dtype=float), index=quarters)
    original = forecast(series)
    series.iloc[-1] = 900
    changed = forecast(series)
    assert original["method"] == "Last quarter"
    assert changed["predictions"] == original["predictions"]
    assert changed["2026Q1"] == 900
    assert changed["validation"] == original["validation"]


def test_paris_snapshot_consistency():
    report = json.loads(SNAPSHOT.read_text())
    assert len(report["districts"]) == 20
    total = 0
    for number, local in report["districts"].items():
        assert len(local["quarterly"]) == 20
        assert min(x["count"] for x in local["quarterly"].values()) >= 10
        total += sum(x["count"] for x in local["quarterly"].values())
        for area in [15, 29, 30, 49, 50, 79, 80, 150]:
            price, lo, hi = estimate(report, int(number), area)
            assert 0 <= lo < price < hi
    assert total == report["total"] == sum(s["accepted"] for s in report["years"].values())
    test = report["test"]
    for name in ["districts", "quarters"]:
        groups = list(test[name].values())
        assert sum(g["sales"] for g in groups) == test["sales"]
        for key in ["mae", "coverage", "unseen_mae"]:
            assert sum(g[key] * g["sales"] for g in groups) / test["sales"] == pytest.approx(
                test[key]
            )
    with pytest.raises(ValueError):
        estimate(report, 1, 151)


def test_default_paris_dashboard_and_market_switching():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert ui.segmented_control(key="dashboard").value == "Paris sales"
    assert not ui.exception and not ui.download_button
    assert "€" in ui.metric[0].value
    old = ui.metric[0].value
    ui.selectbox(key="district").select(5).run()
    assert ui.metric[0].value != old
    assert "below its 90% target" in ui.warning[0].value
    for name in ["Forecast", "Validation", "Data notes"]:
        ui.session_state["paris_view"] = name
        ui.run()
        assert not ui.exception and ui.subheader
    ui.segmented_control(key="dashboard").set_value("India demo").run()
    assert ui.download_button and not ui.exception
    ui.segmented_control(key="dashboard").set_value("Paris sales").run()
    assert not ui.exception and not ui.download_button
