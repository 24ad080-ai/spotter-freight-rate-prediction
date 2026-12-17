# Spotter Freight Rate Prediction

Machine learning pipeline for predicting spot freight transportation rates (`posted_rate`) for the Spotter ML Engineer assessment.

## Project Structure

```text
spotter-freight-rate-prediction/
├── data/
│   ├── train-test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december-chart-inputs.csv
├── models/
│   └── freight_rate_model.joblib
├── reports/
│   ├── technical_report.pdf
│   └── validation_metrics.json
├── scorer_results/
│   └── candidate_december.png
├── train.py
├── score.py
├── requirements.txt
└── validation_predictions.csv
```

## Key Findings & Modeling Approach

1. **Data Quality & Leakage-Free Cleaning**:
   - **Negative Weights**: Corrected 292 sign-flipped negative `weight` values in `train-test.csv` (and 145 in `validation.csv`) using `abs(weight)` with a missingness flag.
   - **Missing `market_index`**: Imputed using same-day median `market_index` (since `market_index` is a market-wide daily signal) with fallback to a Fourier date-harmonic `Ridge` model trained strictly on `train-test.csv`.
   - **`quote_signal` Regime Shift**: `quote_signal` flips between `+0.96` correlation with rate-per-mile (Jan–Mar, Jun, Sep), `-0.98` inverted correlation (Apr–May, Jul, Oct), and uncorrelated random noise in Aug as well as Nov–Dec (`validation.csv`). Excluding `quote_signal` prevented severe out-of-time degradation (August MAE improved from `$125.82` to `$81.78`).
   - **Heavy-Tailed Rate Outliers**: ~1.3% of training records have extreme rate-per-mile outliers (`< 1.0` or `> 5.0 $/mi`). Using L1/Huber losses prevents outliers from distorting normal load pricing.

2. **Two-Stage Hybrid Architecture (Extrapolation-Safe)**:
   - **Stage 1 (`HuberRegressor`)**: Captures linear time trend (`t_days`), Q-end/month-end ramps, weekly Fourier cycles, `market_index`, and equipment-distance interactions—allowing clean temporal extrapolation into Nov–Dec 2025.
   - **Stage 2 (`HistGradientBoostingRegressor`, `loss="absolute_error"` ensemble)**: Models non-linear lane, coordinate, haversine/circuity, weight, equipment, and calendar residuals without raw `month`/`day_of_year` clamping.
   - **December Chart Inputs**: Maps `Lexington` and `Fort Wayne` coordinates from training lookup and forecasts `market_index` via the training-only Fourier date model.

## Validation Results (Expanding-Window Out-of-Time)

| Fold | Train Rows | Val Rows | Overall MAE | Overall RMSE | Overall R² | Inlier MAE | Inlier R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan–Jul → Aug 2025 | 33,718 | 4,759 | `$81.78` | `$613.55` | `0.8269` | `$32.37` | `0.9976` |
| Jan–Aug → Sep 2025 | 38,477 | 4,670 | `$88.93` | `$612.98` | `0.8381` | `$43.24` | `0.9811` |
| Jan–Sep → Oct 2025 | 43,147 | 4,853 | `$94.38` | `$646.50` | `0.8211` | `$34.75` | `0.9961` |

## Setup & Usage

```bash
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Train the model, run rolling validation, and generate predictions:

```bash
python train.py
```

Validate outputs and generate `scorer_results/candidate_december.png`:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```
