"""The shared feature contract and side-effect-free valuation calculations."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/housing.csv"
MODEL = ROOT / "models/linear-v1.json"
REFERENCE_YEAR = 2025  # Fixed snapshot convention inherited from the project.
LABELS = {
    "area": "Floor area",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "house_age": "Home age",
    "location_score": "Location score",
    "amenities_count": "Amenities",
    "distance_city_center": "Distance to centre",
    "demand_index": "Demand index",
}
FEATURES = list(LABELS)


def fingerprint(path: Path) -> str:
    """Normalize line endings so Windows checkouts share the same dataset ID."""
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def load_data(path: Path = DATA) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = (set(FEATURES) - {"house_age"}) | {"year_built", "price"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[sorted(required)].apply(pd.to_numeric, errors="raise")
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Expected complete, finite housing records")
    df["house_age"] = REFERENCE_YEAR - df.pop("year_built")
    if (df.drop(columns=["demand_index", "price"]) % 1).any().any():
        raise ValueError("Expected whole numbers for property attributes")
    if (df < 0).any().any() or (
        df[["area", "price", "bedrooms", "bathrooms"]] <= 0
    ).any().any():
        raise ValueError("Invalid property dimensions, age or price")
    if (
        (df.house_age >= REFERENCE_YEAR).any()
        or (df.demand_index > 1).any()
        or (df.location_score > 10).any()
    ):
        raise ValueError("Invalid build year, demand or location score")
    if df.duplicated(subset=FEATURES).any():
        raise ValueError("Repeated feature rows need grouped splitting")
    return df[FEATURES + ["price"]]


@dataclass(frozen=True)
class Valuation:
    coefficients: np.ndarray
    intercept: float
    means: np.ndarray
    bounds: dict[str, tuple[float, float]]
    report: dict

    @classmethod
    def read(cls, path: Path = MODEL, data: Path = DATA) -> "Valuation":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if (
            obj["version"] != 1
            or obj["features"] != FEATURES
            or obj["year"] != REFERENCE_YEAR
            or obj["dataset"] != fingerprint(data)
        ):
            raise ValueError("Incompatible model or changed dataset")
        weights, means, limits = (
            np.asarray(obj[k], dtype=float) for k in ("weights", "means", "bounds")
        )
        n = len(FEATURES)
        if (
            weights.shape != (n,)
            or means.shape != (n,)
            or limits.shape != (n, 2)
            or not np.isfinite(np.r_[weights, means, limits.ravel(), obj["intercept"]]).all()
            or (limits[:, 0] > means).any()
            or (limits[:, 1] < means).any()
        ):
            raise ValueError("Malformed model parameters")
        report = obj["report"]
        metrics = [
            report[name]
            for name in ("training", "test", "mae", "rmse", "r2", "p90_absolute_error")
        ]
        if (
            not isinstance(report["cv_mae"], dict)
            or report["selected"] != "Linear regression"
            or report["selected"] not in report["cv_mae"]
        ):
            raise ValueError("Missing linear model evaluation")
        for result in report["cv_mae"].values():
            metrics.extend([result["mean"], result["std"]])
        if not np.isfinite(metrics).all():
            raise ValueError("Expected finite evaluation metrics")
        return cls(
            weights,
            float(obj["intercept"]),
            means,
            dict(zip(FEATURES, map(tuple, limits), strict=True)),
            report,
        )

    def _values(self, frame: pd.DataFrame) -> np.ndarray:
        if list(frame.columns) != FEATURES or frame.empty:
            raise ValueError("Expected the ordered housing features")
        values = frame.to_numpy(dtype=float)
        low, high = np.asarray(list(self.bounds.values())).T
        if not np.isfinite(values).all() or (values < low).any() or (values > high).any():
            raise ValueError("Outside the supported training ranges")
        if (values[:, :-1] % 1).any():
            raise ValueError("Only demand can be fractional")
        return values

    def predict(self, frame: pd.DataFrame, adjustment: int = 0) -> np.ndarray:
        if not -10 <= adjustment <= 20:
            raise ValueError("Adjustment must be between -10 and 20 percent")
        return (self._values(frame) @ self.coefficients + self.intercept) * (
            1 + adjustment / 100
        )

    def explain(self, frame: pd.DataFrame) -> tuple[float, np.ndarray]:
        """Exact independent-feature linear SHAP using the entire training background."""
        baseline = self.intercept + self.means @ self.coefficients
        return float(baseline), (self._values(frame) - self.means) * self.coefficients


def projection(price: float, growth: int, years: int) -> pd.DataFrame:
    """Compound a hypothetical annual rate from the adjusted starting value."""
    if not np.isfinite(price) or price <= 0 or not -10 <= growth <= 15 or not 1 <= years <= 10:
        raise ValueError("Invalid scenario")
    t = np.arange(years + 1)
    return pd.DataFrame({"Year": t, "Value": price * (1 + growth / 100) ** t})
