# Technical review and interview guide

## What changed

The original Streamlit app used a random forest, eight numeric features and a user-selected multiplier. The first review priority was the meaning of its output, followed by model integrity, UI, privacy and repeatable deployment.

| Original behaviour | Current behaviour |
| --- | --- |
| A straight line generated with NumPy was labelled historical prices and extrapolated | Users set a rate and horizon, starting with the selected property's adjusted estimate |
| Price was classified as fair or overpriced using the entire dataset's mean and standard deviation | A descriptive histogram filters by floor area and bedrooms and reports the sample size |
| Only one estimator and a single rounded R² score | Five-fold MAE comparison of three regressors and a separate test report |
| An unpinned environment loaded a 43,787,601-byte pickle | Pinned direct dependencies, separate training tools and 1,554 bytes of versioned JSON |
| The offline script used four features and the model expected eight | One ordered schema, signed attributions, a global beeswarm and a single-row waterfall |
| Slider limits allowed inputs well beyond the sample | Training bounds drive inputs and are checked again by inference |
| Each rerun executed all tabs, made repeated predictions and attempted geocoding | Only the active view runs, a single batch computes the area curve and maps require explicit search |
| User-entered location text was interpolated into popup HTML | Validated public place names go to the geocoder, and only numeric property details enter the popup |
| No automated checks, installation guide or screenshots | Tests, a read-only GitHub Actions workflow, deployment notes and browser captures |

The original CSV and the author's Git history remain intact. Removing the old model from the branch tip does not shrink existing Git history.

## A two-minute demonstration

1. Show the default two-bedroom home. Set market adjustment to zero, then restore +5%. Explain which figure comes from the model and which comes from the user.
2. Open **Price drivers**. The default area is roughly 300 sq ft below the training mean. At about ₹3,500 per additional sq ft, that explains a roughly ₹10.5 lakh negative contribution to the base value.
3. In **Compare**, change only the floor area from 1,500 to 2,000 sq ft. With the default adjustment, the estimated difference is about ₹18.37 lakh. Show why the price per square foot can fall while total cost rises.
4. In **Growth**, try a negative annual change. Then open **Model** and explain why this demo needs new data before it could be used for underwriting.

## Questions to prepare for

### Why use linear regression when the project already had a forest?

The same folds gave linear regression a much lower MAE. A linear model can share a single slope across the entire floor-area range. A forest averages observations inside leaves, which approximates smooth trends in steps. The simpler model also supports exact additive explanations and inexpensive inference. This conclusion depends on the dataset.

### Why is the test score so high?

Inspection of the supplied records suggests near-formulaic prices. In particular, the remaining errors after a linear fit vary systematically with distance. A diagnostic using reciprocal distance across the full CSV nearly reconstructed the target. This is a warning about data realism. That diagnostic is exploratory and is excluded from the benchmark. The split checks performance on similar rows, with no independent external validation. Avoid presenting R² as a percentage of properties priced correctly.

### How do you reduce leakage?

A fixed feature list excludes price and coordinates. Age uses a fixed reference year. The dataset loader refuses identical feature vectors, which would require grouped splitting. Models are compared within the training partition, and all means, coefficients and supported input bounds come from training. There are no property IDs with which to detect all repeated listings. If dates and identifiers become available, group by property and test on later sales.

### How do explanations work without importing SHAP in the app?

For fitted weights `w`, intercept `b`, training means `m` and inputs `x`, the baseline is `b + w · m`. Feature i contributes `w_i × (x_i − m_i)`. Adding all terms gives `b + w · x`. This is the independent-feature linear SHAP solution. The offline script checks it against the SHAP library on every test record. Correlated variables can make isolated changes unrealistic.

### How would you improve reliability?

The current JSON carries a dataset digest, version, ordered features, means, limits, coefficients and metrics. The digest catches mismatched data, not malicious replacement of both files. Protect releases, review diffs and use trusted build infrastructure. The app caches resources, so restart it after an artifact update. An unexpected model winner halts export to prevent deploying incompatible explanations.

Before production, establish data rights, remove unnecessary location precision at ingestion, define score collection, test distribution drift, measure subgroup errors and calibrate intervals on independent sales. Review external map terms, accessibility and load limits. A public multi-worker deployment needs a shared search quota or a different geocoding arrangement.

## Verification for contributors

Install the development requirements and follow the [README test commands](../README.md#reproduce-and-test). Review any change to metrics or example values. For UI changes, run Streamlit and check the following in a browser.

- At 1,440 and 390 pixels wide, verify the sidebar, overflow navigation, chart labels and export. Wait for the chart to render before taking a screenshot.
- Change the floor area from 1,500 to 1,700 sq ft. The default adjusted estimate should move from ₹1,13,24,310 to ₹1,20,59,240 for the checked-in model.
- Switch views, return and confirm that comparison and growth values were preserved.
- Search a public neighbourhood only when external requests are appropriate. Check that the satellite tiles load and the marker opens. Simulate failures with the mocked tests.
- Keep credentials, derived plots, virtual environments and serialized Python objects out of commits.

## Paris sales interview extension

Switch to **Paris sales** and show the same floor area in two districts. Explain why the displayed estimate uses a different window from the 2025 holdout. A clean evaluation freezes the estimator before observing the test year. The later refit uses that year only after the evaluation.

Show the 6th arrondissement in **Validation**. Its coverage was about 75% even though overall coverage was close to 90%. This illustrates the difference between marginal and local coverage. Explain why you would reserve new sales before changing the calibration scheme. Finish by comparing the quarterly forecast error in €/m² with the property-level error in euros. The units and prediction targets differ. See [Paris methods](paris.md).
