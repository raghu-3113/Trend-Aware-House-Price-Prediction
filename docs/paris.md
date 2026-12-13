# Paris apartment sales · data and methods

## Source and reuse

France’s Direction générale des Finances publiques (DGFiP) produces [Demandes de valeurs foncières](https://www.data.gouv.fr/datasets/5c4ae55a634f4117716d5656/) from notarised transactions and cadastral data. This project uses [Geo-DVF from data.gouv.fr](https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees), [Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2018/11/open-licence.pdf), department 75 files updated **18 May 2026**, accessed 13 December 2026. The analysis is independent and has no official endorsement.

The source contains personal data. The publisher prohibits indirect re-identification and external search-engine indexing of individual records. Do not publish the raw files, link records to individuals or place source files in a public serving directory. The online builder reads each compressed download in memory and parses only eight fields. No address, parcel number, coordinate, individual transaction, exact date or transaction identifier is exported. The app serves [summary statistics](../models/paris-v1.json) and fitted rates only. Time-series cells below ten sales are suppressed.

## Reproduce the snapshot

From the repository root after installing the runtime requirements, run the following.

```bash
python -m paris.build
python -m pytest -q tests/test_paris.py  # requires requirements-dev.txt
```

The builder downloads five [annual archives](https://files.data.gouv.fr/geo-dvf/latest/csv/) using the path `{year}/departements/75.csv.gz`. For an offline rebuild, use `python -m paris.build --directory /private/path` with matching files named `2021.csv.gz` through `2025.csv.gz`. The hash of each compressed file must match [the pinned manifest](../paris/build.py). The application and CI tests require no Geo-DVF downloads.

The upstream URL contains `latest` and can change. A mismatch stops publication. For a new release, review the licence and schema, check for missing periods, verify file digests and update attribution. Advance training, calibration and test windows together, rerun the backtest and compare sample counts and coverage before release. Refresh date labels, tests and screenshots too. The snapshot has no automatic update job.

## Population and bias

There were 420,058 source rows. A transaction may appear in multiple rows and its declared consideration can recur. Within each annual file the builder rejects every repeated transaction ID **before** selecting apartment rows. It retains ordinary sales (`Vente`) of apartments in Paris districts 75101–75120 with 15–150 m² of recorded built area and 1–6 main rooms. It divides declared value in EUR by built area and retains €1,000–50,000/m². This broad price filter removes nominal transfers and extreme values but also uses the outcome to define the evaluation population.

| Sale year | Retained sales |
| --- | ---: |
| 2021 | 14,174 |
| 2022 | 9,554 |
| 2023 | 7,852 |
| 2024 | 7,374 |
| 2025 | 8,478 |
| **Total** | **47,432** |

Bundled transactions are underrepresented, single rows can still include multiple lots, and different deeds can concern the same apartment. Built area differs from certified living area. Room count filters the population but does not enter the model. District, size and time cannot capture condition, floor, exact street or renovation quality. The figures describe the filtered sample. The change in its median from €9,524/m² in 2024 to €9,682/m² in 2025 (+1.7%) is sensitive to the mix of homes sold.

## Estimation and prediction intervals

The estimator multiplies floor area by the training median in the selected district and area band (15–29, 30–49, 50–79 or 80–150 m²). Bands with fewer than 25 sales fall back to the district median. Medians limit the influence of outliers, but band boundaries can cause jumps in estimated price.

| Stage | Historical validation | Dashboard refit |
| --- | --- | --- |
| Fit | Jan 2023 – Jun 2024, 11,504 sales | Jan 2024 – Jun 2025, 11,477 sales |
| Calibrate | Jul – Dec 2024, 3,722 sales | Jul – Dec 2025, 4,375 sales |
| Test | Jan – Dec 2025, 8,478 sales | No subsequent test period in this snapshot |

Split conformal calibration sorts the absolute errors per square metre and selects the one-based rank `ceil(0.90 × (n + 1))`. Multiply this pooled radius by the new area, then add and subtract it around the estimate with a floor of zero. Future exchangeability is uncertain under market change. The 90% target is marginal across the sample and gives no district-specific guarantee.

- **Time holdout** yielded €75,513 mean absolute error (MAE) and 89.56% interval coverage. District coverage ranged from 75.36% in the 6th to 95.32% in the 20th. Investigate local calibration on a new period before relying on these ranges.
- **Geographic validation** excluded each test district from training in turn and predicted its 2025 sales using the other 19 districts' medians by size band. MAE was €88,638, weighted across individual sales. This measures transfer within Paris.
- **Historical drift** compares each 2025 quarter with the frozen model's €74,642 calibration MAE. Q4 reached €78,576 (+5.3%) and 88.8% coverage. These are monitoring signals. Changes in property mix and seasonality can also affect the metrics.

## Quarterly forecasting

For the citywide median €/m², compare three one-step baselines on eight rolling origins in 2023–24. The latest quarter won with €147.81/m² MAE, ahead of the trailing four-quarter mean (€347.34) and the same quarter one year earlier (€555.53). The chosen rule used only earlier quarters for each of four 2025 predictions. Its test MAE was €114.34/m². At the end of the series it projected €9,661/m² for Q1 2026.

This is a historical simulation with a revised archive. It does not model publication lags or reconstruct exactly what an analyst knew on each date. The Q1 2026 projection remains unscored in this snapshot. Four evaluation quarters are too few to infer long-term forecast quality.

![Observed quarterly medians and walk-forward predictions](images/forecast.png)
![Temporal and geographic validation with quarterly error changes](images/validation.png)
