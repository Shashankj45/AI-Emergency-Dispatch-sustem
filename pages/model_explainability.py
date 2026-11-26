"""Page 8: Model Performance & Explainability — Benchmarks, feature importance, and SHAP."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.shared import get_demand_bundle, get_traffic_bundle, render_simulation_banner

st.title("🧠 How the AI Works")

st.markdown("""
<div class="page-intro-box" style="background:#eff6ff;color:#0f172a;border-left:5px solid #3b82f6;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
Ever wondered <em>why</em> the AI predicts heavy traffic on a road or expects more emergency calls in an area?
This page pulls back the curtain in plain English — showing what signals the AI looks at and how reliable its predictions are.
</div>
""", unsafe_allow_html=True)

render_simulation_banner("All metrics reflect evaluation on synthetic Bengaluru datasets (80% training / 20% held-out testing).")

traffic_bundle = get_traffic_bundle()
demand_bundle = get_demand_bundle()

tab_t, tab_d = st.tabs(["🚦 How Traffic Is Predicted", "📈 How Emergency Demand Is Predicted"])

with tab_t:
    st.subheader(f"Active Traffic Model: {traffic_bundle['best_model_name']}")
    st.markdown(
        "**What it predicts:** How congested each road segment will be and how fast an ambulance can travel on it.  \n"
        "**What signals it uses:** Time of day, day of week, road type (expressway vs. lane), weather, and nearby incidents."
    )

    t_comp = pd.DataFrame(traffic_bundle["comparison"])
    best_t = t_comp[t_comp["model_name"] == traffic_bundle["best_model_name"]].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("🎯 Prediction Fit (R²)", f"{best_t['r2']:.0%}", "Closer to 100% is better")
    m2.metric("📏 Average Error (MAE)", f"{best_t['mae']:.3f}", "On a 0.0–1.0 congestion scale")
    if "tier_accuracy" in best_t:
        m3.metric("🏷️ Category Accuracy", f"{best_t['tier_accuracy']:.0%}", "Low / Moderate / High / Severe")

    c1, c2 = st.columns(2)
    with c1:
        shap_t = pd.DataFrame(traffic_bundle.get("shap_summary") or traffic_bundle["feature_importance"])
        val_col = "mean_abs_shap" if "mean_abs_shap" in shap_t.columns else "importance"
        fig_shap = px.bar(
            shap_t.sort_values(val_col, ascending=True),
            x=val_col,
            y="feature",
            orientation="h",
            title="🔍 Which Signals Matter Most for Traffic?",
            labels={val_col: "Impact on Prediction", "feature": "Input Signal"},
        )
        fig_shap.update_layout(height=340)
        st.plotly_chart(fig_shap, use_container_width=True)

    with c2:
        fig_r2 = px.bar(
            t_comp,
            x="model_name",
            y="r2",
            color="model_name",
            title="🏆 Model Accuracy Comparison (Higher = Better)",
            labels={"model_name": "Model", "r2": "Accuracy Score (R²)"},
        )
        fig_r2.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_r2, use_container_width=True)

    with st.expander("📊 Advanced: Full Model Comparison Table & Technical Details"):
        st.dataframe(t_comp, use_container_width=True, hide_index=True)
        st.caption(
            f"Train rows: {traffic_bundle['train_rows']:,} | Test rows: {traffic_bundle['test_rows']:,}. "
            f"{traffic_bundle['data_source_note']}"
        )

with tab_d:
    st.subheader(f"Active Demand Model: {demand_bundle['best_model_name']}")
    st.markdown(
        "**What it predicts:** Expected number of emergency calls per hour in each Bengaluru zone.  \n"
        "**What signals it uses:** Hour of day, day of week, recent call volume (last 1–3 hours), zone history, and weather.  \n"
        "ℹ️ *Note: Real emergencies happen randomly, so hourly counts naturally vary — these forecasts show broad hotspot patterns, not exact guarantees.*"
    )

    d_comp = pd.DataFrame(demand_bundle["comparison"])
    best_d = d_comp[d_comp["model_name"] == demand_bundle["best_model_name"]].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("📏 Average Error (MAE)", f"{best_d['mae']:.2f} calls/hr", "Lower is better")
    k2.metric("📉 Typical Spread (RMSE)", f"{best_d['rmse']:.2f} calls/hr", "Lower is better")
    k3.metric("🎯 Trend Fit (R²)", f"{best_d['r2']:.0%}", "Expected to be modest due to random calls")

    c3, c4 = st.columns(2)
    with c3:
        shap_d = pd.DataFrame(demand_bundle.get("shap_summary") or demand_bundle["feature_importance"])
        val_col_d = "mean_abs_shap" if "mean_abs_shap" in shap_d.columns else "importance"
        fig_d_imp = px.bar(
            shap_d.sort_values(val_col_d, ascending=True),
            x=val_col_d,
            y="feature",
            orientation="h",
            title="🔍 Which Signals Matter Most for Call Demand?",
            labels={val_col_d: "Impact on Prediction", "feature": "Input Signal"},
        )
        fig_d_imp.update_layout(height=340)
        st.plotly_chart(fig_d_imp, use_container_width=True)

    with c4:
        fig_mae = px.bar(
            d_comp,
            x="model_name",
            y="rmse",
            color="model_name",
            title="🏆 Model Error Comparison (Lower = Better)",
            labels={"model_name": "Model", "rmse": "Error (RMSE, calls/hr)"},
        )
        fig_mae.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_mae, use_container_width=True)

    with st.expander("📊 Advanced: Full Model Comparison Table & Technical Details"):
        st.dataframe(d_comp, use_container_width=True, hide_index=True)
        st.caption(
            f"Train rows: {demand_bundle['train_rows']:,} | Test rows: {demand_bundle['test_rows']:,}. "
            f"{demand_bundle['data_source_note']}"
        )
