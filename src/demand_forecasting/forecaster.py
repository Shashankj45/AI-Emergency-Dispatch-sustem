"""Emergency demand forecasting across Bengaluru zones and hours."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from configs.settings import get_settings
from src.feature_engineering.features import (
    DEMAND_CATEGORICAL_FEATURES,
    DEMAND_NUMERIC_FEATURES,
    engineer_demand_features,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-6
    if not mask.any():
        return 0.0
    return float(100.0 * np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]))


def _build_demand_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), DEMAND_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                DEMAND_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def train_and_evaluate_demand_models(
    demand_df: pd.DataFrame,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Compare Historical Average, Time-Series Lag Ridge, Random Forest, and XGBoost."""
    settings = get_settings()
    seed = settings.random_seed

    feat_df = engineer_demand_features(demand_df, drop_na_lags=True)
    # Chronological 80/20 split by timestamp across all zones (zero future leakage)
    unique_ts = np.sort(feat_df["timestamp_dt"].unique())
    cutoff_ts = unique_ts[int(len(unique_ts) * 0.80)]

    train_df = feat_df[feat_df["timestamp_dt"] < cutoff_ts].copy()
    test_df = feat_df[feat_df["timestamp_dt"] >= cutoff_ts].copy()

    x_cols = DEMAND_NUMERIC_FEATURES + DEMAND_CATEGORICAL_FEATURES
    x_train, y_train = train_df[x_cols], train_df["incident_count"].to_numpy(dtype=float)
    x_test, y_test = test_df[x_cols], test_df["incident_count"].to_numpy(dtype=float)

    results: List[Dict[str, Any]] = []
    pipelines: Dict[str, Any] = {}

    # 1. Historical Average Baseline (zone, hour, is_weekend)
    hist_means = (
        train_df.groupby(["zone", "hour", "is_weekend"])["incident_count"]
        .mean()
        .to_dict()
    )
    global_mean = float(y_train.mean())
    baseline_preds = np.array(
        [
            hist_means.get((r.zone, int(r.hour), int(r.is_weekend)), global_mean)
            for r in test_df.itertuples(index=False)
        ],
        dtype=float,
    )
    results.append(
        {
            "model_name": "Historical Average Baseline",
            "mae": round(float(mean_absolute_error(y_test, baseline_preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, baseline_preds)), 4),
            "r2": round(float(r2_score(y_test, baseline_preds)), 4),
            "smape_pct": round(_smape(y_test, baseline_preds), 2),
        }
    )

    candidates = {
        "Time-Series Lag Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=10, min_samples_leaf=5, random_state=seed, n_jobs=1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=150,
            learning_rate=0.06,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
        ),
    }

    for name, est in candidates.items():
        pipe = Pipeline([("prep", _build_demand_preprocessor()), ("model", est)])
        pipe.fit(x_train, y_train)
        preds = np.clip(pipe.predict(x_test), 0.0, None)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        smape_val = _smape(y_test, preds)
        results.append(
            {
                "model_name": name,
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
                "smape_pct": round(smape_val, 2),
            }
        )
        pipelines[name] = pipe
        logger.info("Demand Model [%s] -> MAE=%.4f, RMSE=%.4f, R2=%.4f", name, mae, rmse, r2)

    results.sort(key=lambda r: (r["rmse"], -r["r2"]))
    # Select best trainable ML pipeline if tied or better than baseline
    ml_results = [r for r in results if r["model_name"] in pipelines]
    best_model_name = ml_results[0]["model_name"]
    best_pipeline = pipelines[best_model_name]

    prep: ColumnTransformer = best_pipeline.named_steps["prep"]
    feature_names = list(prep.get_feature_names_out())
    estimator = best_pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        raw_imp = np.abs(np.asarray(estimator.coef_, dtype=float))

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": raw_imp})
        .sort_values("importance", ascending=False)
        .head(15)
    )

    shap_summary: List[Dict[str, float]] = []
    try:
        x_trans = prep.transform(x_test.iloc[:200])
        if hasattr(estimator, "feature_importances_"):
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(x_trans)
        else:
            explainer = shap.LinearExplainer(estimator, prep.transform(x_train.iloc[:200]))
            shap_vals = explainer.shap_values(x_trans)
        mean_abs_shap = np.abs(np.asarray(shap_vals)).mean(axis=0)
        shap_summary = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
            .sort_values("mean_abs_shap", ascending=False)
            .head(15)
            .to_dict(orient="records")
        )
    except Exception as exc:
        logger.warning("Demand SHAP fallback (%s).", exc)

    bundle = {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "historical_lookup": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in hist_means.items()},
        "global_mean": global_mean,
        "comparison": results,
        "feature_importance": importance_df.to_dict(orient="records"),
        "shap_summary": shap_summary,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "data_source_note": "Evaluated on 90-day synthetic Bengaluru demand history (chronological 80/20 split).",
    }

    if save_artifacts:
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, settings.models_dir / "demand_model_bundle.joblib")
        eval_payload = {k: v for k, v in bundle.items() if k != "pipeline"}
        with (settings.reports_dir / "demand_evaluation.json").open("w", encoding="utf-8") as fh:
            json.dump(eval_payload, fh, indent=2)
        logger.info("Saved demand model bundle (winner: %s).", best_model_name)

    return bundle


class DemandForecaster:
    """Generates hourly and area-wise emergency demand forecasts and hotspot rankings."""

    def __init__(self, bundle: Optional[Dict[str, Any]] = None) -> None:
        self.bundle = bundle or self._load_existing()

    @staticmethod
    def _load_existing() -> Dict[str, Any]:
        path = get_settings().models_dir / "demand_model_bundle.joblib"
        if not path.exists():
            raise FileNotFoundError("Demand model bundle not found. Run training first.")
        return joblib.load(path)

    def forecast_next_24h(
        self,
        recent_demand_df: pd.DataFrame,
        day_of_week: int = 4,
        weather_condition: str = "Clear",
        precipitation_mm: float = 0.0,
    ) -> pd.DataFrame:
        """Recursively forecast hourly demand for the next 24 hours across all 5 zones."""
        zones = sorted(recent_demand_df["zone"].unique())
        pipe: Pipeline = self.bundle["pipeline"]
        x_cols = DEMAND_NUMERIC_FEATURES + DEMAND_CATEGORICAL_FEATURES
        weather_sev = {
            "Clear": 0.0,
            "Cloudy": 0.15,
            "Mist/Fog": 0.40,
            "Light Rain": 0.65,
            "Heavy Rain": 1.00,
        }.get(weather_condition, 0.15)

        df_sorted = recent_demand_df.copy()
        df_sorted["timestamp_dt"] = pd.to_datetime(df_sorted["timestamp"])
        df_sorted = df_sorted.sort_values(["zone", "timestamp_dt"])

        rows = []
        for zone in zones:
            history = list(
                df_sorted[df_sorted["zone"] == zone]["incident_count"].tail(24).astype(float)
            )
            while len(history) < 24:
                history.insert(0, float(self.bundle["global_mean"]))

            for h in range(24):
                is_weekend = 1 if int(day_of_week) >= 5 else 0
                feat_row = pd.DataFrame(
                    [
                        {
                            "hour": h,
                            "day_of_week": int(day_of_week),
                            "is_weekend": is_weekend,
                            "precipitation_mm": float(precipitation_mm),
                            "hour_sin": float(np.sin(2.0 * np.pi * h / 24.0)),
                            "hour_cos": float(np.cos(2.0 * np.pi * h / 24.0)),
                            "dow_sin": float(np.sin(2.0 * np.pi * day_of_week / 7.0)),
                            "dow_cos": float(np.cos(2.0 * np.pi * day_of_week / 7.0)),
                            "is_evening_peak": int(17 <= h <= 22),
                            "weather_severity_score": weather_sev,
                            "lag_1h": history[-1],
                            "lag_2h": history[-2],
                            "lag_3h": history[-3],
                            "lag_24h": history[-24],
                            "rolling_mean_3h": float(np.mean(history[-3:])),
                            "rolling_mean_24h": float(np.mean(history[-24:])),
                            "zone": zone,
                            "weather_condition": weather_condition,
                        }
                    ]
                )
                pred = float(max(0.0, pipe.predict(feat_row[x_cols])[0]))
                history.append(pred)
                rows.append(
                    {
                        "zone": zone,
                        "hour": h,
                        "day_of_week": int(day_of_week),
                        "weather_condition": weather_condition,
                        "predicted_incidents": round(pred, 2),
                    }
                )

        forecast_df = pd.DataFrame(rows)
        return forecast_df
