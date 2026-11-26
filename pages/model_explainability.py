"""Page 9: Model Performance & Explainability — Benchmarks, feature importance, and SHAP."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.shared import get_demand_bundle, get_traffic_bundle, render_simulation_banner

st.title("Model Performance & Explainability (SHAP)")
st.caption("Chronological 80/20 holdout evaluation metrics and SHAP feature attributions across all predictive models.")
render_simulation_banner("All metrics reflect evaluation on synthetic Bengaluru datasets (80% training / 20% chronological test).")

traffic_bundle = get_traffic_bundle()
demand_bundle = get_demand_bundle()

tab_t, tab_d = st.tabs(["Traffic Congestion Prediction", "Emergency Demand Forecasting"])

with tab_t:
    st.subheader(f"Traffic Model Benchmark (Selected: {traffic_bundle['best_model_name']})")
    t_comp = pd.DataFrame(traffic_bundle["comparison"])
    best_t = t_comp[t_comp["model_name"] == traffic_bundle["best_model_name"]].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Test R²", f"{best_t['r2']:.4f}")
    m2.metric("Test MAE", f"{best_t['mae']:.4f}", "Normalized [0, 1] congestion scale")
    if "tier_accuracy" in best_t:
        m3.metric("Congestion Tier Accuracy", f"{best_t['tier_accuracy']:.2%}", "4-class Low / Moderate / High / Severe")

    c1, c2 = st.columns(2)
    with c1:
        shap_t = pd.DataFrame(traffic_bundle.get("shap_summary") or traffic_bundle["feature_importance"])
        val_col = "mean_abs_shap" if "mean_abs_shap" in shap_t.columns else "importance"
        fig_shap = px.bar(
            shap_t.sort_values(val_col, ascending=True),
            x=val_col,
            y="feature",
            orientation="h",
            title="Top Feature Impact (Mean |SHAP|)" if val_col == "mean_abs_shap" else "Feature Importance",
            labels={val_col: "Attribution Magnitude", "feature": "Feature"},
        )
        fig_shap.update_layout(height=340)
        st.plotly_chart(fig_shap, use_container_width=True)

    with c2:
        fig_r2 = px.bar(
            t_comp,
            x="model_name",
            y="r2",
            color="model_name",
            title="Test R² Comparison (Higher is Better)",
            labels={"model_name": "Model", "r2": "R²"},
        )
        fig_r2.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_r2, use_container_width=True)

    with st.expander("Full Model Comparison Table & Metadata"):
        st.dataframe(t_comp, use_container_width=True, hide_index=True)
        st.caption(
            f"Train rows: {traffic_bundle['train_rows']:,} | Test rows: {traffic_bundle['test_rows']:,}. "
            f"{traffic_bundle['data_source_note']}"
        )

with tab_d:
    st.subheader(f"Demand Forecasting Benchmark (Selected: {demand_bundle['best_model_name']})")
    d_comp = pd.DataFrame(demand_bundle["comparison"])
    best_d = d_comp[d_comp["model_name"] == demand_bundle["best_model_name"]].iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric("Test MAE", f"{best_d['mae']:.4f} calls/hr")
    k2.metric("Test RMSE", f"{best_d['rmse']:.4f} calls/hr")
    k3.metric("Test R²", f"{best_d['r2']:.4f}", "Bounded by Poisson arrival variance")

    c3, c4 = st.columns(2)
    with c3:
        shap_d = pd.DataFrame(demand_bundle.get("shap_summary") or demand_bundle["feature_importance"])
        val_col_d = "mean_abs_shap" if "mean_abs_shap" in shap_d.columns else "importance"
        fig_d_imp = px.bar(
            shap_d.sort_values(val_col_d, ascending=True),
            x=val_col_d,
            y="feature",
            orientation="h",
            title="Top Demand Drivers (Mean |SHAP|)" if val_col_d == "mean_abs_shap" else "Feature Importance",
            labels={val_col_d: "Attribution Magnitude", "feature": "Feature"},
        )
        fig_d_imp.update_layout(height=340)
        st.plotly_chart(fig_d_imp, use_container_width=True)

    with c4:
        fig_mae = px.bar(
            d_comp,
            x="model_name",
            y="rmse",
            color="model_name",
            title="Test RMSE Comparison (Lower is Better)",
            labels={"model_name": "Model", "rmse": "RMSE (calls/hr)"},
        )
        fig_mae.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_mae, use_container_width=True)

    with st.expander("Full Model Comparison Table & Metadata"):
        st.dataframe(d_comp, use_container_width=True, hide_index=True)
        st.caption(
            f"Train rows: {demand_bundle['train_rows']:,} | Test rows: {demand_bundle['test_rows']:,}. "
            f"{demand_bundle['data_source_note']}"
        )
