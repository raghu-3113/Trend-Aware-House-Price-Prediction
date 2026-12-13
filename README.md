# Trend-Aware House Price Prediction

**TrendHaus** is an interactive Streamlit project for exploring how a home's attributes affect its estimated price in Indian rupees. A buyer can compare floor plans, inspect a model's reasoning and test market assumptions without confusing those assumptions with observed sales.

![TrendHaus showing a two-bedroom estimate, adjustment and distribution of similar homes](docs/images/overview.png)

> **Dataset scope**
>
> The repository contains 2,000 undated records with unusually regular pricing and no documented source. Treat them as demonstration data. The model has no live market feed, and its sample errors cannot establish real-world appraisal accuracy.

## Run locally

Use Python 3.12. The command below selects the improvement branch. Once it has been merged, omit `--branch improve/valuation-workbench` to use the default branch.

```bash
git clone --branch improve/valuation-workbench https://github.com/raghu-3113/Trend-Aware-House-Price-Prediction.git
cd Trend-Aware-House-Price-Prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In Windows Command Prompt, use `.venv\Scripts\activate.bat` in place of the activation command. After installing dependencies, you can also double-click `run_app.bat`. Open the local URL printed by Streamlit. The fitted model is included. No training step, API key or environment variable is required.

## Try a walkthrough

1. Start with the default **1,500 sq ft, two-bedroom** home. The model estimates **₹1,07,85,057**. The one-time **+5%** adjustment brings it to **₹1,13,24,310**. Setting the slider to zero isolates the model.
2. **Overview** shows price per square foot and a sample distribution for homes with the same number of bedrooms and floor area within ±15%. The default filter matches 72 records. Other characteristics vary. This comparison cannot decide whether a listing is a bargain.
3. **Price drivers** breaks the base estimate into signed contributions. Open the table to see inputs beside training averages.
4. **Compare** holds the other inputs fixed and estimates two floor areas. Switch between total cost and cost per square foot. **Growth** compounds an annual assumption for 1–10 years. It excludes financing, rent and taxes.
5. **Map** looks up a public neighbourhood only after submission. **Model** explains selection and test errors. **Export CSV** downloads the sidebar inputs and estimate without a search string or coordinates.

On phones, open the sidebar with the top-left chevron. The tab bar scrolls horizontally.

<details>
<summary>See the explanation, area comparison and mobile layout</summary>

![Signed input contributions to the base estimate](docs/images/drivers.png)
![Comparison of two floor areas with the total price curve](docs/images/comparison.png)
<img src="docs/images/mobile.png" alt="Single-column price summary on a narrow display" width="320">

</details>

## Architecture

```mermaid
flowchart LR
    CSV[(housing.csv)] --> V[Validate and derive age]
    V --> T[Training folds and model selection]
    T --> E[Evaluate on held-out records]
    E --> J[Versioned JSON]
    J --> P[NumPy prediction and contributions]
    V --> C[Comparable records]
    C --> UI[Streamlit and Altair]
    P --> UI
    UI --> S[Adjustments, growth and CSV]
    UI -->|Explicit search only| M[Nominatim and Esri map]
```

| Path | Responsibility |
| --- | --- |
| `app.py`, `assets/`, `.streamlit/` | Responsive interface, locally drawn illustration, charts and theme |
| `valuation.py` | Data validation, feature order, inference, linear SHAP and growth calculations |
| `train_model.py`, `models/linear-v1.json` | scikit-learn comparison, fitted parameters, bounds, data fingerprint and evaluation report |
| `explainability/shap_analysis.py` | Offline verification with SHAP and Matplotlib |
| `location.py` | Optional geopy, Folium and streamlit-folium integration |
| `tests/`, `.github/workflows/checks.yml` | Regression tests and continuous integration |

The app caches data and model parameters, renders the active tab, and evaluates the price curve in one batch. The runtime reads a small JSON file. It never unpickles the former trained model or imports the training stack.

## How the model was chosen

The input features are floor area, bedrooms, bathrooms, age, location score, amenities count, distance to the city centre and demand index. Age uses `2025 − year_built`, preserving the original snapshot convention across calendar years. Latitude and longitude are excluded. A search cannot supply a location score. The user chooses that score and the demand assumption.

The pipeline checks required numeric fields, rejects missing or non-finite values and refuses duplicate feature vectors that could cross folds. A seeded split reserves 400 rows for testing. The remaining 1,600 rows use the same five shuffled folds for all candidates. The lowest mean absolute error (MAE) determines the winner. The split and estimators use seed 42 where applicable.

| Candidate | Mean validation MAE | Fold standard deviation |
| --- | ---: | ---: |
| Median baseline | ₹21,58,860 | ₹50,879 |
| Original random forest, 300 trees | ₹3,23,066 | ₹13,108 |
| **Linear regression** | **₹27,239** | **₹229** |

The selected linear model was fitted on the 1,600 training rows. Its **400-row test** produced MAE **₹27,299**, RMSE **₹34,488** and R² **0.99983**. The 90th percentile of absolute errors was ₹38,733. These figures apply to unadjusted predictions. The percentile describes past errors in this split and gives no coverage guarantee for an individual property.

The data was explored during development. The pricing pattern is close to a mathematical formula, and the random test split shares that structure. A new market or later time period could behave very differently. See the [recorded metrics and parameters](models/linear-v1.json).

### What “trend-aware” means

- **Base estimate** equals the intercept plus each input multiplied by its fitted coefficient.
- **Linear SHAP** uses the full training background and independent-feature assumption. Each contribution is the coefficient times the difference from that feature's training mean. The baseline plus all contributions reconstructs the base estimate. Contributions describe the model and do not prove causation.
- **Adjusted estimate** equals the base times `1 + adjustment / 100`. The user sets this one-time adjustment from −10% to +20%.
- **Growth scenario** equals the adjusted estimate times `(1 + annual_rate / 100) ^ years`. Construction years cannot substitute for transaction dates. There is no historical price series here to forecast.

## Reproduce and test

From the repository root with the virtual environment active, run the following commands.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
python train_model.py
python explainability/shap_analysis.py
```

Training rewrites the JSON atomically and prints the benchmark. Review changes before committing. If a different estimator wins, export stops for a model-format review. Restart Streamlit after updating the data and artifact. The app verifies the dataset hash when loading. The SHAP script checks all held-out explanations against the library and writes `reports/summary.png` and `reports/example.png` locally.

Tests cover independent refitting, inference, input limits, schema drift, explanation sums, scenario math, widget updates and map failures. GitHub Actions installs dependencies, checks formatting and lint, runs the tests and SHAP verification, retrains, then repeats the model tests.

## Deployment and privacy

For Streamlit Community Cloud, select this repository, the branch containing this revision and `app.py` at the root. Choose Python 3.12 in advanced settings. Keep the root requirements file, CSV, JSON, assets and Streamlit configuration together. No secrets are needed. Check the default estimate, CSV download and optional map in the deployed app.

For a self-hosted service, install the runtime dependencies and start `python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true`. Use `/_stcore/health` for readiness. Configure TLS and access controls at the hosting layer.

The valuation runs locally without a network lookup. Use only public place names for map searches. The server sends the query to Nominatim, caches up to 128 results for 24 hours and spaces requests by at least 1.1 seconds per process. The browser loads third-party map assets and Esri imagery. Review the [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/) and [Esri terms](https://www.esri.com/en-us/legal/terms/master-agreement) before public rollout. For heavier traffic, disable the optional search or arrange a suitable provider with shared limits.

## Next steps

Obtain licensed, dated sales and document sampling and feature definitions. Evaluate on later transactions and unseen neighbourhoods, inspect errors by price band, then test interval calibration before advertising market accuracy. A first practical question is whether distance effects remain nonlinear on independent sales.

Created by [Raghu](https://github.com/raghu-3113). See the [technical review and interview guide](docs/engineering.md). The repository has no license file and the data's reuse terms are undocumented. Confirm rights before redistribution.
