"""Phase 4 tests: traffic prediction & demand forecasting training, metrics, and inference."""

from __future__ import annotations

from configs.settings import get_settings
from src.data_processing.etl_pipeline import load_processed_datasets
from src.demand_forecasting.forecaster import DemandForecaster, train_and_evaluate_demand_models
from src.traffic_prediction.trainer import TrafficPredictor, train_and_evaluate_traffic_models


def test_traffic_model_training_and_inference() -> None:
    ds = load_processed_datasets()
    bundle = train_and_evaluate_traffic_models(ds["traffic_observations"], save_artifacts=True)

    assert len(bundle["comparison"]) == 4
    model_names = {r["model_name"] for r in bundle["comparison"]}
    assert model_names == {"Linear Regression", "Random Forest", "Gradient Boosting", "XGBoost"}

    best = bundle["comparison"][0]
    assert best["model_name"] == bundle["best_model_name"]
    assert best["r2"] > 0.70
    assert best["rmse"] < 0.12
    assert best["tier_accuracy"] > 0.70
    assert len(bundle["feature_importance"]) > 0

    predictor = TrafficPredictor(bundle)
    preds = predictor.predict_edges(
        ds["road_edges"], hour=18, day_of_week=2, weather_condition="Heavy Rain", precipitation_mm=14.0
    )
    assert len(preds) == len(ds["road_edges"])
    assert preds["predicted_congestion"].between(0.05, 0.96).all()
    assert (preds["estimated_speed_kmph"] > 0).all()

    settings = get_settings()
    assert (settings.models_dir / "traffic_model_bundle.joblib").exists()
    assert (settings.reports_dir / "traffic_evaluation.json").exists()


def test_demand_model_training_and_forecasting() -> None:
    ds = load_processed_datasets()
    bundle = train_and_evaluate_demand_models(ds["historical_demand"], save_artifacts=True)

    assert len(bundle["comparison"]) == 4
    ml_best = [r for r in bundle["comparison"] if r["model_name"] == bundle["best_model_name"]][0]
    assert ml_best["mae"] < 2.0
    assert ml_best["rmse"] < 2.2
    assert ml_best["r2"] > 0.15

    forecaster = DemandForecaster(bundle)
    fc = forecaster.forecast_next_24h(
        ds["historical_demand"], day_of_week=4, weather_condition="Light Rain", precipitation_mm=4.0
    )
    assert len(fc) == 24 * 5
    assert set(fc["zone"].unique()) == {"Central", "East", "North", "South", "West"}
    assert (fc["predicted_incidents"] >= 0).all()

    settings = get_settings()
    assert (settings.models_dir / "demand_model_bundle.joblib").exists()
    assert (settings.reports_dir / "demand_evaluation.json").exists()
