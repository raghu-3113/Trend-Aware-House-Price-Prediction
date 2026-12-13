"""Build an aggregate-only report from the pinned Paris Geo-DVF archive.

Run with python -m paris.build. No addresses, IDs or individual sales are exported.
"""

import argparse
import hashlib
import io
import json
from math import ceil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from paris import BANDS, SNAPSHOT

SOURCE = "https://files.data.gouv.fr/geo-dvf/latest/csv/{year}/departements/75.csv.gz"
HASHES = {
    2021: "522417155ff3fdc55f424e6cf39d099fbd782ae39d9f7e62ed9d8766cd062e9b",
    2022: "8c01ec183c755510772905bbb2ebc972b3d8e694b1fb0192f28c5b015178c904",
    2023: "67c1728674c741360b2ee46f510721f24877aa2d15a02624f62082055b798469",
    2024: "e909ea2eb803ae4b1260c991879e40b273764a8582edb47fb1b70202c36cbc55",
    2025: "b8110139f4f2c1c83fce33e6a5a7d7f17ab95ffccbc255292edc08f6781a8e51",
}
FIELDS = [
    "id_mutation",
    "date_mutation",
    "nature_mutation",
    "type_local",
    "code_commune",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "valeur_fonciere",
]


def read_year(year: int, directory: Path | None) -> pd.DataFrame:
    if directory is None:
        with urlopen(SOURCE.format(year=year), timeout=60) as response:
            content = response.read()
    else:
        content = (directory / f"{year}.csv.gz").read_bytes()
    if hashlib.sha256(content).hexdigest() != HASHES[year]:
        raise ValueError(
            f"{year} archive changed. Review source and license before updating hashes."
        )
    return pd.read_csv(io.BytesIO(content), compression="gzip", usecols=FIELDS)


def clean(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Reject multi-line deeds before selecting apartments to avoid bundled prices."""
    dates = pd.to_datetime(raw.date_mutation, format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or not dates.dt.year.eq(year).all():
        raise ValueError("Unexpected sale dates")
    valid = (
        raw.id_mutation.notna()
        & ~raw.id_mutation.duplicated(keep=False)
        & raw.nature_mutation.eq("Vente")
        & raw.type_local.eq("Appartement")
        & raw.code_commune.isin(range(75101, 75121))
        & raw.surface_reelle_bati.between(15, 150)
        & raw.nombre_pieces_principales.isin(range(1, 7))
    )
    df = (
        pd.DataFrame(
            {
                "date": dates,
                "district": raw.code_commune - 75100,
                "area": raw.surface_reelle_bati,
                "price": raw.valeur_fonciere,
            }
        )
        .loc[valid]
        .copy()
    )
    df["rate"] = df.price / df.area
    df = df[df.rate.between(1000, 50000)].copy()
    df["band"] = pd.cut(df.area, [14] + [hi for _, hi in BANDS], labels=False)
    return df


def fit(train: pd.DataFrame) -> pd.DataFrame:
    """Use district medians when fewer than 25 apartments support a size band."""
    by_size = train.groupby(["district", "band"]).rate.agg(["size", "median"])
    medians = (
        by_size["median"]
        .where(by_size["size"] >= 25)
        .unstack()
        .reindex(columns=range(len(BANDS)))
    )
    fallback = train.groupby("district").rate.median()
    return medians.apply(lambda col: col.fillna(fallback)).round(2)


def predict(rates: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    index = pd.MultiIndex.from_frame(rows[["district", "band"]])
    return rates.stack().loc[index].to_numpy()


def radius(errors: np.ndarray) -> float:
    """Finite-sample split conformal order statistic, in EUR/m²."""
    rank = ceil((len(errors) + 1) * 0.90)
    if rank > len(errors) or not np.isfinite(errors).all():
        raise ValueError("Insufficient finite calibration scores")
    return float(np.sort(errors)[rank - 1])


def window(data: pd.DataFrame, year: int):
    sample = data[data.date.dt.year.between(year - 1, year)]
    split = pd.Timestamp(year, 7, 1)
    training = sample[sample.date < split]
    calibration = sample[sample.date >= split]
    rates = fit(training)
    scores = abs(calibration.rate.to_numpy() - predict(rates, calibration))
    return (
        training,
        rates,
        {
            "train": len(training),
            "calibration": len(calibration),
            "radius": radius(scores),
            "calibration_mae": float(np.mean(scores * calibration.area)),
        },
    )


def assess(data: pd.DataFrame) -> dict:
    train, rates, report = window(data, 2024)
    test = data[data.date.dt.year == 2025].copy()
    estimate = predict(rates, test)
    test["error"] = abs(test.price - estimate * test.area)
    test["covered"] = abs(test.rate - estimate) <= report["radius"]
    # Leave each test district out of the training pool entirely.
    test["unseen_error"] = np.nan
    for district, held in test.groupby("district"):
        rest = train.loc[train.district != district]
        city = rest.groupby("band").rate.median()
        test.loc[held.index, "unseen_error"] = abs(held.price - held.area * held.band.map(city))
    if test.unseen_error.isna().any():
        raise ValueError("Incomplete geography benchmark")

    def stats(group):
        return {
            "sales": len(group),
            "mae": float(group.error.mean()),
            "coverage": float(group.covered.mean()),
            "unseen_mae": float(group.unseen_error.mean()),
        }

    report.update(stats(test))
    report["districts"] = {str(int(k)): stats(v) for k, v in test.groupby("district")}
    report["quarters"] = {
        str(k): stats(v) for k, v in test.groupby(test.date.dt.to_period("Q"))
    }
    return report


def forecast(series: pd.Series) -> dict:
    """Choose a one-quarter baseline on 2023–24 and score it walk-forward in 2025."""
    methods = {
        "Last quarter": series.shift(1),
        "Same quarter last year": series.shift(4),
        "Four-quarter mean": series.shift(1).rolling(4).mean(),
    }
    valid = series.loc["2023":"2024"]
    scores = {
        key: float((pred.loc[valid.index] - valid).abs().mean())
        for key, pred in methods.items()
    }
    winner = min(scores, key=scores.get)
    test = series.loc["2025"]
    predicted = methods[winner].loc[test.index]
    next_rate = {
        "Last quarter": series.iloc[-1],
        "Same quarter last year": series.iloc[-4],
        "Four-quarter mean": series.tail(4).mean(),
    }[winner]
    return {
        "method": winner,
        "validation": scores,
        "mae": float((predicted - test).abs().mean()),
        "predictions": {str(k): float(v) for k, v in predicted.items()},
        "2026Q1": float(next_rate),
    }


def summary(rows: pd.DataFrame) -> dict:
    def aggregate(group):
        return {"count": len(group), "median": round(float(group.rate.median()), 2)}

    # Small cells are omitted, never represented as zero prices.
    return {
        "quarterly": {
            str(k): aggregate(v)
            for k, v in rows.groupby(rows.date.dt.to_period("Q"))
            if len(v) >= 10
        },
        "annual": {
            str(k): aggregate(v) for k, v in rows.groupby(rows.date.dt.year) if len(v) >= 10
        },
    }


def build(directory: Path | None) -> dict:
    frames = []
    counts = {}
    for year in HASHES:
        raw = read_year(year, directory)
        sales = clean(raw, year)
        counts[str(year)] = {"raw_rows": len(raw), "accepted": len(sales)}
        frames.append(sales)
    data = pd.concat(frames, ignore_index=True)
    _, rates, latest = window(data, 2025)
    districts = {}
    for district, rows in data.groupby("district"):
        districts[str(int(district))] = {**summary(rows), "rates": rates.loc[district].tolist()}
    quarterly = data.groupby(data.date.dt.to_period("Q")).rate.median()
    return {
        "version": 1,
        "source_date": "2026-05-18",
        "years": counts,
        "total": len(data),
        "city": summary(data),
        "districts": districts,
        "latest": latest,
        "test": assess(data),
        "forecast": forecast(quarterly),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="Offline directory containing YEAR.csv.gz files"
    )
    args = parser.parse_args()
    snapshot = build(args.directory)
    temp = SNAPSHOT.with_suffix(".tmp")
    temp.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(SNAPSHOT)
    print(f"Published aggregates for {snapshot['total']:,} eligible sales")
