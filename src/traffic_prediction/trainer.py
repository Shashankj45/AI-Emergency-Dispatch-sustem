"""Multi-model traffic congestion prediction training, evaluation, and SHAP explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from configs.settings import get_settings
from src.feature_engineering.features import (
    TRAFFIC_CATEGORICAL_FEATURES,
    TRAFFIC_NUMERIC_FEATURES,
    engineer_traffic_features,
)
from src.route_optimization.road_network import WEATHER_SPEED_FACTOR
from src.utils.geo import clamp
from src.utils.logger import get_logger

logger = get_logger(__name__)


def categorize_congestion(values: np.ndarray) -> np.ndarray:
    """Bucket continuous congestion [0, 1] into Low/Moderate/High/Severe labels."""
    bins = np.empty(len(values), dtype=object)
    bins[values < 0.35] = "Low"
    bins[(values >= 0.35) & (values < 0.60)] = "Moderate"
    bins[(values >= 0.60) & (values < 0.80)] = "High"
    bins[values >= 0.80] = "Severe"
    return bins


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), TRAFFIC_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                TRAFFIC_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def train_and_evaluate_traffic_models(
    traffic_df: pd.DataFrame,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train Linear Regression, Random Forest, Gradient Boosting, and XGBoost on traffic data."""
    settings = get_settings()
    seed = settings.random_seed

    df = engineer_traffic_features(traffic_df)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp_dt").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    feature_cols = TRAFFIC_NUMERIC_FEATURES + TRAFFIC_CATEGORICAL_FEATURES
    x_train, y_train = train_df[feature_cols], train_df["congestion_level"].to_numpy()
    x_test, y_test = test_df[feature_cols], test_df["congestion_level"].to_numpy()
    y_test_cat = categorize_congestion(y_test)

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=4, random_state=seed, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=140, learning_rate=0.07, max_depth=5, random_state=seed
        ),
        "XGBoost": XGBRegressor(
            n_estimators=160,
            learning_rate=0.07,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
        ),
    }

    results: List[Dict[str, Any]] = []
    pipelines: Dict[str, Pipeline] = {}

    for name, estimator in candidate_models.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("model", estimator)])
        pipe.fit(x_train, y_train)
        preds = np.clip(pipe.predict(x_test), 0.01, 0.99)
        pred_cat = categorize_congestion(preds)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        cls_acc = float(accuracy_score(y_test_cat, pred_cat))
        cls_f1 = float(f1_score(y_test_cat, pred_cat, average="macro"))

        # Derived travel speed evaluation on held-out test set
        w_factor = test_df["weather_condition"].map(WEATHER_SPEED_FACTOR).fillna(1.0).to_numpy()
        pred_speed = np.clip(
            test_df["speed_limit_kmph"].to_numpy() * (1.0 - 0.76 * (preds ** 1.15)) * w_factor,
            5.5,
            test_df["speed_limit_kmph"].to_numpy(),
        )
        speed_mae = float(mean_absolute_error(test_df["observed_speed_kmph"].to_numpy(), pred_speed))

        results.append(
            {
                "model_name": name,
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
                "tier_accuracy": round(cls_acc, 4),
                "tier_macro_f1": round(cls_f1, 4),
                "speed_mae_kmph": round(speed_mae, 2),
            }
        )
        pipelines[name] = pipe
        logger.info(
            "Traffic Model [%s] -> MAE=%.4f, RMSE=%.4f, R2=%.4f, TierAcc=%.3f",
            name,
            mae,
            rmse,
            r2,
            cls_acc,
        )

    results.sort(key=lambda r: (r["rmse"], -r["r2"]))
    best_model_name = results[0]["model_name"]
    best_pipeline = pipelines[best_model_name]

    # Feature names & explainability (feature importance + SHAP)
    prep: ColumnTransformer = best_pipeline.named_steps["prep"]
    feature_names = list(prep.get_feature_names_out())
    estimator = best_pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_imp = np.abs(np.asarray(estimator.coef_, dtype=float))
    else:
        raw_imp = np.zeros(len(feature_names), dtype=float)

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": raw_imp})
        .sort_values("importance", ascending=False)
        .head(15)
    )

    shap_summary: List[Dict[str, float]] = []
    try:
        sample_x = x_test.iloc[:200]
        x_trans = prep.transform(sample_x)
        if hasattr(estimator, "feature_importances_") and not isinstance(estimator, GradientBoostingRegressor):
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(x_trans)
        elif isinstance(estimator, GradientBoostingRegressor):
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(x_trans)
        else:
            explainer = shap.LinearExplainer(estimator, prep.transform(x_train.iloc[:200]))
            shap_vals = explainer.shap_values(x_trans)

        mean_abs_shap = np.abs(np.asarray(shap_vals)).mean(axis=0)
        shap_df = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
            .sort_values("mean_abs_shap", ascending=False)
            .head(15)
        )
        shap_summary = shap_df.to_dict(orient="records")
    except Exception as exc:
        logger.warning("SHAP computation fallback (%s); using model feature importances.", exc)

    bundle = {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "comparison": results,
        "feature_importance": importance_df.to_dict(orient="records"),
        "shap_summary": shap_summary,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "data_source_note": "Evaluated on synthetic Bengaluru traffic observations (chronological 80/20 split).",
    }

    if save_artifacts:
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, settings.models_dir / "traffic_model_bundle.joblib")
        eval_payload = {k: v for k, v in bundle.items() if k != "pipeline"}
        with (settings.reports_dir / "traffic_evaluation.json").open("w", encoding="utf-8") as fh:
            json.dump(eval_payload, fh, indent=2)
        logger.info("Saved traffic model bundle (winner: %s).", best_model_name)

    return bundle


class TrafficPredictor:
    """Loads or trains the traffic congestion model and serves segment predictions."""

    def __init__(self, bundle: Optional[Dict[str, Any]] = None) -> None:
        self.bundle = bundle or self._load_existing()

    @staticmethod
    def _load_existing() -> Dict[str, Any]:
        path = get_settings().models_dir / "traffic_model_bundle.joblib"
        if not path.exists():
            raise FileNotFoundError("Traffic model bundle not found. Run training first.")
        return joblib.load(path)

    def predict_edges(
        self,
        edges_df: pd.DataFrame,
        hour: int,
        day_of_week: int,
        weather_condition: str = "Clear",
        precipitation_mm: float = 0.0,
        visibility_km: float = 10.0,
        nearby_incident_edges: Optional[set[str]] = None,
    ) -> pd.DataFrame:
        """Predict congestion_level, speed, and travel time for all road edges."""
        nearby = nearby_incident_edges or set()
        input_df = edges_df[
            ["edge_id", "road_name", "road_type", "zone", "length_km", "lanes", "speed_limit_kmph", "base_congestion"]
        ].copy()
        input_df["hour"] = int(hour)
        input_df["day_of_week"] = int(day_of_week)
        input_df["is_weekend"] = 1 if int(day_of_week) >= 5 else 0
        input_df["weather_condition"] = str(weather_condition)
        input_df["precipitation_mm"] = float(precipitation_mm)
        input_df["visibility_km"] = float(visibility_km)
        input_df["nearby_incident"] = input_df["edge_id"].isin(nearby).astype(int)

        feat_df = engineer_traffic_features(input_df)
        x_cols = TRAFFIC_NUMERIC_FEATURES + TRAFFIC_CATEGORICAL_FEATURES
        preds = np.clip(self.bundle["pipeline"].predict(feat_df[x_cols]), 0.05, 0.96)

        w_factor = WEATHER_SPEED_FACTOR.get(weather_condition, 1.0)
        est_speeds = np.array(
            [
                clamp(sl * (1.0 - 0.76 * (c ** 1.15)) * w_factor, 5.5, sl)
                for sl, c in zip(input_df["speed_limit_kmph"], preds)
            ]
        )
        est_minutes = (input_df["length_km"].to_numpy() / est_speeds) * 60.0

        out = input_df.copy()
        out["predicted_congestion"] = np.round(preds, 4)
        out["predicted_category"] = categorize_congestion(preds)
        out["estimated_speed_kmph"] = np.round(est_speeds, 2)
        out["expected_travel_time_min"] = np.round(est_minutes, 2)
        return out
