"""Train and evaluate the Spotter freight rate prediction model.

Produces:
- validation_predictions.csv (12,000 rows matching validation_predictions_template.csv)
- data/december-chart-inputs.csv (updated predicted_rate column for Dec 1-31, 2025)
- models/freight_rate_model.joblib (serialized hybrid model bundle)
- reports/validation_metrics.json (out-of-time validation metrics)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OrdinalEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "train-test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_FILE = DATA_DIR / "december-chart-inputs.csv"

NUM_RESIDUAL_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "haversine",
    "circuity",
    "dlat",
    "dlon",
    "weight_clean",
    "weight_is_na",
    "market_index",
    "dom",
    "days_to_month_end",
    "dow",
    "q_end_ramp",
    "m_end_ramp",
]
CAT_FEATURES = ["pickup", "delivery", "equipment"]


def market_index_time_features(dt_series: pd.Series) -> np.ndarray:
    """Build annual and weekly Fourier terms for forecasting missing market_index."""
    doy = dt_series.dt.dayofyear.values
    dow = dt_series.dt.dayofweek.values
    return np.column_stack(
        [
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(4.0 * np.pi * doy / 365.25),
            np.cos(4.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(4.0 * np.pi * dow / 7.0),
            np.cos(4.0 * np.pi * dow / 7.0),
        ]
    )


def build_city_coord_lookup(
    train_df: pd.DataFrame,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Extract deterministic city-to-coordinate mappings from training records."""
    pickup_coords = (
        train_df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().to_dict("index")
    )
    delivery_coords = (
        train_df.groupby("delivery")[["delivery_lat", "delivery_lon"]]
        .first()
        .to_dict("index")
    )
    return pickup_coords, delivery_coords


def engineer_features(
    df: pd.DataFrame,
    pickup_coords: dict[str, dict[str, float]],
    delivery_coords: dict[str, dict[str, float]],
    mi_model: Ridge,
    mi_fallback: float,
) -> pd.DataFrame:
    """Clean inputs and construct temporal, spatial, and market features.

    Note: `quote_signal` is intentionally excluded because exploratory analysis
    showed regime flips across months (+0.96 vs -0.98) and collapse to
    uncorrelated noise in August as well as in November-December.
    """
    d = df.copy()
    dt = pd.to_datetime(d["date"], errors="coerce")
    if dt.isna().any():
        raise ValueError("Invalid dates found in input dataframe")

    if "pickup_lat" not in d.columns:
        d["pickup_lat"] = d["pickup"].map(lambda c: pickup_coords[c]["pickup_lat"])
        d["pickup_lon"] = d["pickup"].map(lambda c: pickup_coords[c]["pickup_lon"])
        d["delivery_lat"] = d["delivery"].map(lambda c: delivery_coords[c]["delivery_lat"])
        d["delivery_lon"] = d["delivery"].map(lambda c: delivery_coords[c]["delivery_lon"])

    if "market_index" not in d.columns:
        d["market_index"] = mi_model.predict(market_index_time_features(dt))
    else:
        d["market_index"] = d["market_index"].fillna(
            d.groupby("date")["market_index"].transform("median")
        )
        missing_mi = d["market_index"].isna()
        if missing_mi.any():
            d.loc[missing_mi, "market_index"] = mi_model.predict(
                market_index_time_features(dt[missing_mi])
            )
        d["market_index"] = d["market_index"].fillna(mi_fallback)

    d["t_days"] = (dt - pd.Timestamp("2025-01-01")).dt.days.astype(float)
    d["dow"] = dt.dt.dayofweek
    d["dom"] = dt.dt.day
    d["days_in_month"] = dt.dt.days_in_month
    d["days_to_month_end"] = d["days_in_month"] - d["dom"]
    d["is_q_end_month"] = dt.dt.month.isin([3, 6, 9, 12]).astype(float)
    d["q_end_ramp"] = d["is_q_end_month"] * np.clip((d["dom"] - 14.0) / 16.0, 0.0, 1.0)
    d["m_end_ramp"] = np.clip((d["dom"] - 20.0) / 10.0, 0.0, 1.0)
    d["sin_dow"] = np.sin(2.0 * np.pi * d["dow"] / 7.0)
    d["cos_dow"] = np.cos(2.0 * np.pi * d["dow"] / 7.0)

    # Fix corrupted negative weight sign-flips observed in train and validation
    d["weight_clean"] = d["weight"].abs()
    d["weight_is_na"] = d["weight"].isna().astype(float)

    earth_radius_miles = 3958.8
    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [d["pickup_lat"], d["pickup_lon"], d["delivery_lat"], d["delivery_lon"]],
    )
    a = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    d["haversine"] = 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a))
    d["circuity"] = d["distance"] / np.maximum(d["haversine"], 1.0)
    d["dlat"] = d["delivery_lat"] - d["pickup_lat"]
    d["dlon"] = d["delivery_lon"] - d["pickup_lon"]
    return d


def stage1_design_matrix(d: pd.DataFrame) -> np.ndarray:
    """Create extrapolatable linear/trend design matrix for Stage 1 Huber model."""
    return np.column_stack(
        [
            d["distance"],
            d["t_days"] * d["distance"] / 1000.0,
            d["t_days"] / 100.0,
            d["q_end_ramp"] * d["distance"],
            d["m_end_ramp"] * d["distance"],
            d["market_index"] * d["distance"],
            (d["equipment"] == "Reefer").astype(float) * d["distance"],
            (d["equipment"] == "Flatbed").astype(float) * d["distance"],
            d["sin_dow"] * d["distance"],
            d["cos_dow"] * d["distance"],
        ]
    )


def fit_hybrid_model(train_df: pd.DataFrame) -> dict:
    """Fit Stage-1 trend model, market_index forecaster, and Stage-2 L1 GBDT ensemble."""
    pickup_coords, delivery_coords = build_city_coord_lookup(train_df)

    dt_series = pd.to_datetime(train_df["date"])
    daily_mi = (
        train_df.assign(dt=dt_series)
        .groupby("dt")["market_index"]
        .mean()
        .dropna()
        .reset_index()
    )
    mi_model = Ridge(alpha=1.0).fit(
        market_index_time_features(daily_mi["dt"]), daily_mi["market_index"]
    )
    mi_fallback = float(train_df["market_index"].median())

    train_feat = engineer_features(
        train_df, pickup_coords, delivery_coords, mi_model, mi_fallback
    )
    y_train = train_df["posted_rate"].values

    s1_model = HuberRegressor(max_iter=1000, alpha=1.0)
    X_s1 = stage1_design_matrix(train_feat)
    s1_model.fit(X_s1, y_train)
    residuals = y_train - s1_model.predict(X_s1)

    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", NUM_RESIDUAL_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_FEATURES,
            ),
        ]
    )
    X_res = preprocessor.fit_transform(train_feat[NUM_RESIDUAL_FEATURES + CAT_FEATURES])
    cat_indices = [len(NUM_RESIDUAL_FEATURES) + i for i in range(len(CAT_FEATURES))]

    hgb_1 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=800,
        learning_rate=0.04,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        l2_regularization=1.0,
        categorical_features=cat_indices,
        random_state=42,
    ).fit(X_res, residuals)

    hgb_2 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=1000,
        learning_rate=0.03,
        max_leaf_nodes=127,
        min_samples_leaf=25,
        l2_regularization=2.0,
        categorical_features=cat_indices,
        random_state=123,
    ).fit(X_res, residuals)

    return {
        "pickup_coords": pickup_coords,
        "delivery_coords": delivery_coords,
        "mi_model": mi_model,
        "mi_fallback": mi_fallback,
        "s1_model": s1_model,
        "preprocessor": preprocessor,
        "hgb_models": [hgb_1, hgb_2],
    }


def predict_hybrid(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Predict positive freight rates using the trained hybrid model bundle."""
    feat = engineer_features(
        df,
        bundle["pickup_coords"],
        bundle["delivery_coords"],
        bundle["mi_model"],
        bundle["mi_fallback"],
    )
    s1_pred = bundle["s1_model"].predict(stage1_design_matrix(feat))
    X_res = bundle["preprocessor"].transform(
        feat[NUM_RESIDUAL_FEATURES + CAT_FEATURES]
    )
    res_pred = np.mean([m.predict(X_res) for m in bundle["hgb_models"]], axis=0)
    return np.maximum(s1_pred + res_pred, 0.01)


def run_rolling_validation(train_df: pd.DataFrame) -> list[dict]:
    """Evaluate expanding-window out-of-time folds on August, September, and October."""
    dt = pd.to_datetime(train_df["date"])
    fold_results: list[dict] = []

    print("\nROLLING TIME-SERIES VALIDATION (Expanding Window)")
    print("-------------------------------------------------")
    for val_month, label in [
        (8, "Jan-Jul -> Aug 2025"),
        (9, "Jan-Aug -> Sep 2025"),
        (10, "Jan-Sep -> Oct 2025"),
    ]:
        tr_split = train_df.loc[dt.dt.month < val_month].copy()
        va_split = train_df.loc[dt.dt.month == val_month].copy()

        bundle = fit_hybrid_model(tr_split)
        preds = predict_hybrid(bundle, va_split)
        y_true = va_split["posted_rate"].values

        mae = float(mean_absolute_error(y_true, preds))
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        r2 = float(r2_score(y_true, preds))

        rpm = y_true / va_split["distance"].values
        norm_mask = (rpm >= 1.0) & (rpm <= 5.0)
        norm_mae = float(mean_absolute_error(y_true[norm_mask], preds[norm_mask]))
        norm_rmse = float(
            np.sqrt(mean_squared_error(y_true[norm_mask], preds[norm_mask]))
        )
        norm_r2 = float(r2_score(y_true[norm_mask], preds[norm_mask]))

        fold_results.append(
            {
                "fold": label,
                "train_rows": int(len(tr_split)),
                "val_rows": int(len(va_split)),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4),
                "inlier_mae": round(norm_mae, 2),
                "inlier_rmse": round(norm_rmse, 2),
                "inlier_r2": round(norm_r2, 4),
            }
        )
        print(
            f"{label:20s} | n_tr={len(tr_split):5d}, n_va={len(va_split):4d} | "
            f"MAE=${mae:.2f} | RMSE=${rmse:.2f} | R2={r2:.4f} "
            f"(Inlier MAE=${norm_mae:.2f}, R2={norm_r2:.4f})"
        )

    return fold_results


def main() -> None:
    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_FILE).dropna(subset=["posted_rate"]).reset_index(drop=True)
    print(f"Training dataset shape: {train_df.shape}")

    fold_results = run_rolling_validation(train_df)
    metrics_path = REPORT_DIR / "validation_metrics.json"
    metrics_path.write_text(json.dumps(fold_results, indent=2), encoding="utf-8")
    print(f"\nSaved validation metrics to {metrics_path}")

    print("\nTraining final hybrid model on all 48,000 records...")
    final_bundle = fit_hybrid_model(train_df)

    print("\nPredicting 12,000 validation loads...")
    validation_df = pd.read_csv(VALIDATION_FILE)
    template_df = pd.read_csv(TEMPLATE_FILE)

    if validation_df["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values in validation.csv")
    if template_df["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values in validation_predictions_template.csv")
    if set(template_df["load_id"]) != set(validation_df["load_id"]):
        raise ValueError("Validation IDs do not match template IDs")

    val_preds = predict_hybrid(final_bundle, validation_df)
    pred_map = dict(zip(validation_df["load_id"], val_preds))
    template_df["predicted_rate"] = template_df["load_id"].map(pred_map).round(2)
    if template_df["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate values after mapping")

    output_predictions = BASE_DIR / "validation_predictions.csv"
    template_df[["load_id", "predicted_rate"]].to_csv(output_predictions, index=False)
    print(f"Created {output_predictions}")

    print("\nPredicting December 2025 fixed-lane rates...")
    december_df = pd.read_csv(DECEMBER_FILE)
    december_df["predicted_rate"] = np.round(
        predict_hybrid(final_bundle, december_df), 2
    )
    december_df.to_csv(DECEMBER_FILE, index=False)
    print(f"Updated {DECEMBER_FILE}")

    model_path = MODEL_DIR / "freight_rate_model.joblib"
    joblib.dump(final_bundle, model_path)
    print(f"Saved final model bundle to {model_path}")
    print("\nALL TASKS COMPLETED!")


if __name__ == "__main__":
    main()
