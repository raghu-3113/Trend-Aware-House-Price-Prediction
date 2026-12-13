"""Generate global and individual SHAP plots with the deployed parameters."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import shap

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_model import split_data
from valuation import ROOT, Valuation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    model = Valuation.read()
    train, test, _, _ = split_data()
    background = shap.maskers.Independent(train, max_samples=len(train))
    explainer = shap.LinearExplainer((model.coefficients, model.intercept), background)
    explanations = explainer(test)
    baseline, values = model.explain(test)
    np.testing.assert_allclose(explanations.values, values, atol=1e-6)
    np.testing.assert_allclose(explanations.base_values, baseline)
    target = ROOT / "reports"
    target.mkdir(exist_ok=True)
    for name, plot, rows in [
        ("summary", shap.plots.beeswarm, explanations),
        ("example", shap.plots.waterfall, explanations[0]),
    ]:
        plot(rows, show=False)
        plt.savefig(target / f"{name}.png", bbox_inches="tight")
        plt.close()
    print(f"SHAP parity verified on {len(test)} records. Charts saved to {target}")


if __name__ == "__main__":
    main()
