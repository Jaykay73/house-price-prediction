"""Washington Home Valuation Studio — Modern Streamlit UI for House Price Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import RAW_FEATURE_COLUMNS, group_shap_contributions

st.set_page_config(
    page_title="Washington Home Valuation Studio",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "house_price_model.joblib"
SHAP_PATH = ARTIFACTS_DIR / "shap_explainer_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_metadata.json"
MARKET_PATH = ARTIFACTS_DIR / "cleaned_market_data.csv"

CONDITION_LABELS = {
    1: "1 — Poor (Major repairs needed)",
    2: "2 — Fair (Dated / worn)",
    3: "3 — Average (Standard upkeep)",
    4: "4 — Good (Well maintained)",
    5: "5 — Excellent (Turnkey / updated)",
}

VIEW_LABELS = {
    0: "0 — None",
    1: "1 — Fair",
    2: "2 — Average",
    3: "3 — Good",
    4: "4 — Panoramic / Exceptional",
}

PRESETS: dict[str, dict] = {
    "Seattle Classic": {
        "city": "Seattle",
        "statezip": "WA 98115",
        "bedrooms": 3,
        "bathrooms": 1.75,
        "sqft_living": 1650,
        "sqft_basement": 400,
        "sqft_lot": 5200,
        "floors": 1.5,
        "yr_built": 1948,
        "is_renovated": False,
        "yr_renovated": 2005,
        "condition": 4,
        "view": 0,
        "waterfront": False,
    },
    "Bellevue Executive": {
        "city": "Bellevue",
        "statezip": "WA 98006",
        "bedrooms": 4,
        "bathrooms": 2.75,
        "sqft_living": 3100,
        "sqft_basement": 0,
        "sqft_lot": 9800,
        "floors": 2.0,
        "yr_built": 1998,
        "is_renovated": False,
        "yr_renovated": 2010,
        "condition": 4,
        "view": 1,
        "waterfront": False,
    },
    "Mercer Island Waterfront": {
        "city": "Mercer Island",
        "statezip": "WA 98040",
        "bedrooms": 5,
        "bathrooms": 4.0,
        "sqft_living": 4800,
        "sqft_basement": 1100,
        "sqft_lot": 14500,
        "floors": 2.0,
        "yr_built": 1992,
        "is_renovated": True,
        "yr_renovated": 2011,
        "condition": 5,
        "view": 4,
        "waterfront": True,
    },
    "Kent Suburban": {
        "city": "Kent",
        "statezip": "WA 98042",
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1850,
        "sqft_basement": 0,
        "sqft_lot": 7600,
        "floors": 2.0,
        "yr_built": 1989,
        "is_renovated": False,
        "yr_renovated": 2008,
        "condition": 3,
        "view": 0,
        "waterfront": False,
    },
}


@st.cache_resource(show_spinner="Loading valuation model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner="Loading SHAP explainer...")
def load_shap_bundle() -> dict:
    return joblib.load(SHAP_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_market_data() -> pd.DataFrame:
    return pd.read_csv(MARKET_PATH)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #0F766E 65%, #115E59 100%);
            color: #F8FAFC;
            padding: 1.5rem 1.85rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.35);
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0 0 0.95rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .metric-pill {
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 4px 12px -6px rgba(15, 23, 42, 0.08);
            height: 100%;
        }
        .kpi-card-primary {
            background: linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%);
            border: 1px solid #99F6E4;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.32rem;
        }
        .kpi-value {
            font-size: 1.68rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin-bottom: 0.28rem;
        }
        .kpi-value-primary {
            color: #0F766E;
        }
        .kpi-sub {
            font-size: 0.83rem;
            color: #475569;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .sidebar-section-header {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #0F766E;
            margin: 0.85rem 0 0.35rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state(city_to_zips: dict[str, list[str]]) -> None:
    if "initialized" not in st.session_state:
        default_preset = PRESETS["Seattle Classic"]
        for key, val in default_preset.items():
            st.session_state[key] = val
        if st.session_state["city"] not in city_to_zips:
            first_city = next(iter(city_to_zips))
            st.session_state["city"] = first_city
            st.session_state["statezip"] = city_to_zips[first_city][0]
        st.session_state["initialized"] = True


def apply_preset(preset_name: str, city_to_zips: dict[str, list[str]]) -> None:
    preset = PRESETS[preset_name]
    for key, val in preset.items():
        st.session_state[key] = val
    city = st.session_state["city"]
    if city in city_to_zips and st.session_state["statezip"] not in city_to_zips[city]:
        st.session_state["statezip"] = city_to_zips[city][0]


def predict_with_interval(
    model,
    df_rows: pd.DataFrame,
    log_q10: float,
    log_q90: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds = np.maximum(model.predict(df_rows[RAW_FEATURE_COLUMNS]), 1.0)
    log_preds = np.log1p(preds)
    low = np.maximum(np.expm1(log_preds + log_q10), 1.0)
    high = np.maximum(np.expm1(log_preds + log_q90), preds)
    return preds, low, high


def compute_local_shap(
    shap_bundle: dict,
    row_df: pd.DataFrame,
    predicted_price: float,
) -> pd.DataFrame:
    shap_pipe = shap_bundle["pipeline"]
    fe_step = shap_pipe.regressor_.named_steps["fe"]
    prep_step = shap_pipe.regressor_.named_steps["prep"]
    lgb_model = shap_pipe.regressor_.named_steps["model"]

    X_fe = fe_step.transform(row_df[RAW_FEATURE_COLUMNS])
    X_trans = prep_step.transform(X_fe)
    contrib = lgb_model.booster_.predict(X_trans, pred_contrib=True)[0]
    shap_vals = contrib[:-1]
    base_price = float(shap_bundle["base_dollar_value"])
    return group_shap_contributions(
        shap_bundle["feature_names"],
        shap_vals,
        base_price=base_price,
        predicted_price=predicted_price,
    )


def find_comparable_homes(
    market_df: pd.DataFrame,
    prop: dict,
    top_k: int = 6,
) -> pd.DataFrame:
    df = market_df.copy()
    same_zip = (df["statezip"] == prop["statezip"]).astype(float)
    same_city = (df["city"] == prop["city"]).astype(float)

    dist = (
        np.abs(df["sqft_living"] - prop["sqft_living"]) / 500.0
        + np.abs(df["bedrooms"] - prop["bedrooms"]) * 0.75
        + np.abs(df["bathrooms"] - prop["bathrooms"]) * 0.65
        + np.abs(df["waterfront"] - int(prop["waterfront"])) * 4.0
        + np.abs(df["view"] - prop["view"]) * 0.45
        + np.abs(df["yr_built"] - prop["yr_built"]) / 35.0
        + (1.0 - same_city) * 2.2
        + (1.0 - same_zip) * 1.4
    )
    df["similarity_score"] = np.clip(100.0 - dist * 9.5, 10.0, 99.9).round(1)
    df["_dist"] = dist
    comps = df.nsmallest(top_k, "_dist").drop(columns=["_dist"]).reset_index(drop=True)
    return comps


def render_waterfall_chart(
    shap_df: pd.DataFrame,
    base_price: float,
    predicted_price: float,
) -> go.Figure:
    ordered = shap_df.sort_values("Abs_Log_SHAP", ascending=False).copy()
    measures = ["absolute"] + ["relative"] * len(ordered) + ["total"]
    labels = ["Market Baseline"] + ordered["Driver"].tolist() + ["Estimated Value"]
    values = [base_price] + ordered["Dollar_Impact"].tolist() + [predicted_price]
    text_labels = (
        [f"${base_price:,.0f}"]
        + [f"{v:+,.0f}" for v in ordered["Dollar_Impact"]]
        + [f"${predicted_price:,.0f}"]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text_labels,
            textposition="outside",
            connector={"line": {"color": "#CBD5E1", "width": 1.3}},
            increasing={"marker": {"color": "#0F766E"}},
            decreasing={"marker": {"color": "#DC2626"}},
            totals={"marker": {"color": "#0F172A"}},
        )
    )
    y_vals = [base_price]
    running = base_price
    for d in ordered["Dollar_Impact"]:
        running += d
        y_vals.append(running)
    y_vals.append(predicted_price)
    y_min = max(0.0, min(y_vals) * 0.82)
    y_max = max(y_vals) * 1.15

    fig.update_layout(
        title="How the Model Built This Valuation (Local TreeSHAP Drivers)",
        height=430,
        margin=dict(t=55, b=35, l=20, r=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(title="Property Value ($)", tickprefix="$", range=[y_min, y_max], gridcolor="#F1F5F9"),
        xaxis=dict(tickangle=-18),
        showlegend=False,
    )
    return fig


def main() -> None:
    inject_custom_css()

    if not all(p.exists() for p in [MODEL_PATH, SHAP_PATH, META_PATH, MARKET_PATH]):
        st.error(
            "Model artifacts not found in `artifacts/`. Please run `house_price_prediction.ipynb` first to train and export the pipeline."
        )
        st.stop()

    model = load_model()
    shap_bundle = load_shap_bundle()
    metadata = load_metadata()
    market_df = load_market_data()

    cities = metadata["cities_sorted_by_count"]
    city_to_zips = metadata["city_to_zips"]
    log_q10 = float(metadata["conformal_80"]["log_residual_q10"])
    log_q90 = float(metadata["conformal_80"]["log_residual_q90"])
    test_metrics = metadata["test_metrics"]

    init_session_state(city_to_zips)

    # =========================================================================
    # SIDEBAR: PROPERTY CONFIGURATOR
    # =========================================================================
    with st.sidebar:
        st.markdown("## 🏡 Property Configurator")
        st.caption("Load a realistic preset or customize any home attribute.")

        st.markdown('<div class="sidebar-section-header">Quick Presets</div>', unsafe_allow_html=True)
        p_col1, p_col2 = st.columns(2)
        p_col1.button(
            "Seattle Classic",
            on_click=apply_preset,
            args=("Seattle Classic", city_to_zips),
            width="stretch",
        )
        p_col2.button(
            "Bellevue Exec",
            on_click=apply_preset,
            args=("Bellevue Executive", city_to_zips),
            width="stretch",
        )
        p_col3, p_col4 = st.columns(2)
        p_col3.button(
            "Mercer Waterfront",
            on_click=apply_preset,
            args=("Mercer Island Waterfront", city_to_zips),
            width="stretch",
        )
        p_col4.button(
            "Kent Suburban",
            on_click=apply_preset,
            args=("Kent Suburban", city_to_zips),
            width="stretch",
        )

        st.markdown('<div class="sidebar-section-header">Location</div>', unsafe_allow_html=True)
        selected_city = st.selectbox("City", options=cities, key="city")
        available_zips = city_to_zips.get(selected_city, ["WA 98103"])
        if st.session_state["statezip"] not in available_zips:
            st.session_state["statezip"] = available_zips[0]
        selected_zip = st.selectbox("State & ZIP Code", options=available_zips, key="statezip")

        st.markdown('<div class="sidebar-section-header">Living Space & Layout</div>', unsafe_allow_html=True)
        sqft_living = st.slider(
            "Total Living Area (sqft)",
            min_value=500,
            max_value=9500,
            step=50,
            key="sqft_living",
        )
        max_basement = max(0, int(sqft_living) - 300)
        if st.session_state["sqft_basement"] > max_basement:
            st.session_state["sqft_basement"] = max_basement
        sqft_basement = st.slider(
            "Basement Area (sqft)",
            min_value=0,
            max_value=max(max_basement, 0),
            step=50,
            key="sqft_basement",
            disabled=(max_basement == 0),
        )
        sqft_above = int(sqft_living) - int(sqft_basement)
        st.caption(f"Above-ground living area: **{sqft_above:,} sqft**")

        sqft_lot = st.number_input(
            "Lot Size (sqft)",
            min_value=800,
            max_value=300000,
            step=250,
            key="sqft_lot",
        )
        b_col1, b_col2 = st.columns(2)
        bedrooms = b_col1.number_input("Bedrooms", min_value=1, max_value=9, step=1, key="bedrooms")
        bathrooms = b_col2.number_input(
            "Bathrooms", min_value=0.5, max_value=8.0, step=0.25, format="%.2f", key="bathrooms"
        )
        floors = st.select_slider("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5], key="floors")

        st.markdown('<div class="sidebar-section-header">Quality, Age & Amenities</div>', unsafe_allow_html=True)
        yr_built = st.slider("Year Built", min_value=1900, max_value=2014, step=1, key="yr_built")
        is_renovated = st.checkbox("Renovated Since Construction?", key="is_renovated", disabled=(yr_built >= 2014))
        if is_renovated and yr_built < 2014:
            min_ren = int(yr_built) + 1
            if st.session_state["yr_renovated"] < min_ren:
                st.session_state["yr_renovated"] = min(2014, min_ren + 10)
            yr_renovated_input = st.slider(
                "Renovation Year", min_value=min_ren, max_value=2014, step=1, key="yr_renovated"
            )
            effective_yr_renovated = int(yr_renovated_input)
        else:
            effective_yr_renovated = 0

        condition = st.select_slider(
            "Property Condition",
            options=[1, 2, 3, 4, 5],
            format_func=lambda c: CONDITION_LABELS[c],
            key="condition",
        )
        view = st.select_slider(
            "View Quality",
            options=[0, 1, 2, 3, 4],
            format_func=lambda v: VIEW_LABELS[v],
            key="view",
        )
        waterfront = st.toggle("Waterfront Property", key="waterfront")

    # Assemble input DataFrame matching RAW_FEATURE_COLUMNS
    current_prop = {
        "bedrooms": float(bedrooms),
        "bathrooms": float(bathrooms),
        "sqft_living": float(sqft_living),
        "sqft_lot": float(sqft_lot),
        "floors": float(floors),
        "waterfront": int(waterfront),
        "view": int(view),
        "condition": int(condition),
        "sqft_above": float(sqft_above),
        "sqft_basement": float(sqft_basement),
        "yr_built": int(yr_built),
        "yr_renovated": int(effective_yr_renovated),
        "city": str(selected_city),
        "statezip": str(selected_zip),
    }
    input_df = pd.DataFrame([current_prop], columns=RAW_FEATURE_COLUMNS)

    pred_arr, low_arr, high_arr = predict_with_interval(model, input_df, log_q10, log_q90)
    pred_price = float(pred_arr[0])
    low_price = float(low_arr[0])
    high_price = float(high_arr[0])
    pred_ppsf = pred_price / max(float(sqft_living), 1.0)

    zip_info = metadata["zip_stats"].get(selected_zip)
    city_info = metadata["city_stats"].get(selected_city, metadata["market_summary"])
    ref_label = f"{selected_zip} Median" if zip_info and zip_info["count"] >= 10 else f"{selected_city} Median"
    ref_median = zip_info["median_price"] if (zip_info and zip_info["count"] >= 10) else city_info["median_price"]
    pct_vs_ref = (pred_price - ref_median) / max(ref_median, 1.0) * 100.0

    # =========================================================================
    # HERO HEADER BANNER
    # =========================================================================
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Washington Home Valuation Studio</div>
            <div class="hero-subtitle">
                Interactive Residential Valuation, TreeSHAP Driver Attribution &amp; Market Intelligence
                powered by <b>{metadata['champion_model']}</b>
            </div>
            <div class="pill-row">
                <span class="metric-pill">Test R²: {test_metrics['R2']:.3f}</span>
                <span class="metric-pill">Median Error: ${test_metrics['MedAE']:,.0f}</span>
                <span class="metric-pill">Mean % Error: {test_metrics['MAPE']:.1f}%</span>
                <span class="metric-pill">80% Interval Coverage: {metadata['conformal_80']['empirical_test_coverage_pct']:.1f}%</span>
                <span class="metric-pill">Trained on {metadata['cleaning_audit']['cleaned_rows']:,} Verified Sales</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "💰 Instant Valuation & Drivers",
        "🧪 What-If Simulator",
        "🗺️ Market Explorer",
        "📦 Batch Scoring & Model Card",
    ])

    # =========================================================================
    # TAB 1: INSTANT VALUATION & DRIVERS
    # =========================================================================
    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card kpi-card-primary">
                    <div class="kpi-label">Estimated Market Value</div>
                    <div class="kpi-value kpi-value-primary">${pred_price:,.0f}</div>
                    <div class="kpi-sub">{selected_city}, {selected_zip}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">80% Conformal Range</div>
                    <div class="kpi-value" style="font-size:1.35rem;">${low_price:,.0f} – ${high_price:,.0f}</div>
                    <div class="kpi-sub">Calibrated from OOF log-residuals</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Est. Price / Sqft</div>
                    <div class="kpi-value">${pred_ppsf:,.0f}/sf</div>
                    <div class="kpi-sub">{selected_city} median: ${city_info['median_ppsf']:,.0f}/sf</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            sign_color = "#0F766E" if pct_vs_ref >= 0 else "#D97706"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">vs. {ref_label}</div>
                    <div class="kpi-value" style="color:{sign_color};">{pct_vs_ref:+.1f}%</div>
                    <div class="kpi-sub">Area median: ${ref_median:,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

        shap_df = compute_local_shap(shap_bundle, input_df, pred_price)
        col_wf, col_tbl = st.columns([1.65, 1.0])
        with col_wf:
            wf_fig = render_waterfall_chart(
                shap_df,
                base_price=float(shap_bundle["base_dollar_value"]),
                predicted_price=pred_price,
            )
            st.plotly_chart(wf_fig, width="stretch")

        with col_tbl:
            st.markdown("#### Driver Breakdown")
            st.caption(
                f"Baseline market anchor: **${float(shap_bundle['base_dollar_value']):,.0f}**. "
                "Positive drivers push valuation above baseline; negative drivers pull below."
            )
            driver_view = shap_df[["Driver", "Dollar_Impact"]].copy()
            st.dataframe(
                driver_view,
                hide_index=True,
                width="stretch",
                column_config={
                    "Driver": st.column_config.TextColumn("Feature Group"),
                    "Dollar_Impact": st.column_config.NumberColumn("Dollar Impact", format="$%+,.0f"),
                },
            )

        st.markdown("#### Comparable Market Sales (Comps)")
        st.caption("Top 6 closest historical transactions from the cleaned reference market dataset.")
        comps = find_comparable_homes(market_df, current_prop, top_k=6)
        comps_display = comps[
            [
                "city", "statezip", "price", "price_per_sqft", "sqft_living",
                "bedrooms", "bathrooms", "yr_built", "condition", "waterfront", "similarity_score",
            ]
        ].copy()
        comps_display["waterfront"] = comps_display["waterfront"].map({0: "No", 1: "Yes"})
        st.dataframe(
            comps_display,
            hide_index=True,
            width="stretch",
            column_config={
                "city": "City",
                "statezip": "ZIP",
                "price": st.column_config.NumberColumn("Sold Price", format="$%,.0f"),
                "price_per_sqft": st.column_config.NumberColumn("$/Sqft", format="$%,.0f"),
                "sqft_living": st.column_config.NumberColumn("Living Sqft", format="%,d"),
                "bedrooms": st.column_config.NumberColumn("Beds", format="%.0f"),
                "bathrooms": st.column_config.NumberColumn("Baths", format="%.2f"),
                "yr_built": st.column_config.NumberColumn("Built", format="%d"),
                "condition": "Cond.",
                "waterfront": "Waterfront",
                "similarity_score": st.column_config.ProgressColumn(
                    "Similarity", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )

    # =========================================================================
    # TAB 2: WHAT-IF SIMULATOR
    # =========================================================================
    with tab2:
        st.markdown("### Renovation & Upgrade ROI Simulator")
        st.caption(
            "Test hypothetical property improvements against your current baseline configuration and observe real-time valuation sensitivity."
        )

        u1, u2, u3, u4, u5 = st.columns(5)
        add_sqft = u1.slider("Add Living Area (+sqft)", 0, 1500, 0, step=100)
        add_baths = u2.selectbox("Add Bathrooms", [0.0, 0.5, 1.0, 1.5, 2.0])
        target_cond = u3.select_slider(
            "Target Condition",
            options=[1, 2, 3, 4, 5],
            value=int(condition),
        )
        sim_renovation = u4.checkbox("Modern Renovation (2014)", value=(effective_yr_renovated > 0))
        sim_waterfront = u5.checkbox("Waterfront Access", value=bool(waterfront))

        sim_prop = dict(current_prop)
        sim_prop["sqft_living"] = float(sqft_living + add_sqft)
        sim_prop["sqft_above"] = float(sqft_above + add_sqft)
        sim_prop["bathrooms"] = float(bathrooms + add_baths)
        sim_prop["condition"] = int(target_cond)
        if sim_renovation and sim_prop["yr_built"] < 2014:
            sim_prop["yr_renovated"] = 2014
        if sim_waterfront:
            sim_prop["waterfront"] = 1
            sim_prop["view"] = max(int(sim_prop["view"]), 3)

        sim_df = pd.DataFrame([sim_prop], columns=RAW_FEATURE_COLUMNS)
        sim_pred, sim_lo, sim_hi = predict_with_interval(model, sim_df, log_q10, log_q90)
        sim_price = float(sim_pred[0])
        uplift_dollar = sim_price - pred_price
        uplift_pct = uplift_dollar / max(pred_price, 1.0) * 100.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline Valuation", f"${pred_price:,.0f}")
        m2.metric("Upgraded Valuation", f"${sim_price:,.0f}", delta=f"${uplift_dollar:+,.0f}")
        m3.metric("Estimated Value Uplift", f"{uplift_pct:+.1f}%", delta=f"80% Band: ${sim_lo[0]:,.0f}–${sim_hi[0]:,.0f}")

        st.markdown("---")
        c_left, c_right = st.columns(2)

        # Sensitivity Curve 1: Living Area Scaling
        with c_left:
            scales = np.linspace(0.60, 1.60, 15)
            area_rows = []
            for s in scales:
                r = dict(current_prop)
                new_liv = max(500.0, round(current_prop["sqft_living"] * s, -1))
                r["sqft_living"] = new_liv
                r["sqft_above"] = max(300.0, new_liv - r["sqft_basement"])
                area_rows.append(r)
            area_df = pd.DataFrame(area_rows, columns=RAW_FEATURE_COLUMNS)
            a_pred, a_lo, a_hi = predict_with_interval(model, area_df, log_q10, log_q90)

            fig_area = go.Figure()
            fig_area.add_trace(
                go.Scatter(
                    x=area_df["sqft_living"],
                    y=a_hi,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                )
            )
            fig_area.add_trace(
                go.Scatter(
                    x=area_df["sqft_living"],
                    y=a_lo,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(15, 118, 110, 0.14)",
                    name="80% Confidence Band",
                )
            )
            fig_area.add_trace(
                go.Scatter(
                    x=area_df["sqft_living"],
                    y=a_pred,
                    mode="lines+markers",
                    line=dict(color="#0F766E", width=2.8),
                    name="Predicted Price",
                )
            )
            fig_area.add_trace(
                go.Scatter(
                    x=[sqft_living],
                    y=[pred_price],
                    mode="markers",
                    marker=dict(color="#DC2626", size=12, symbol="star"),
                    name="Current Config",
                )
            )
            fig_area.update_layout(
                title="Sensitivity: Living Area (sqft) vs. Valuation",
                xaxis_title="Living Area (sqft)",
                yaxis_title="Predicted Price ($)",
                yaxis_tickprefix="$",
                height=390,
                plot_bgcolor="#FFFFFF",
                margin=dict(t=50, b=35, l=20, r=20),
            )
            st.plotly_chart(fig_area, width="stretch")

        # Sensitivity Curve 2: Condition & View Matrix
        with c_right:
            cv_rows = []
            for v_val in [0, 1, 2, 3, 4]:
                for c_val in [1, 2, 3, 4, 5]:
                    r = dict(current_prop)
                    r["view"] = v_val
                    r["condition"] = c_val
                    cv_rows.append(r)
            cv_df = pd.DataFrame(cv_rows, columns=RAW_FEATURE_COLUMNS)
            cv_preds, _, _ = predict_with_interval(model, cv_df, log_q10, log_q90)
            cv_df["Predicted_Price"] = cv_preds

            fig_cv = px.line(
                cv_df,
                x="condition",
                y="Predicted_Price",
                color="view",
                markers=True,
                title="Sensitivity: Condition (1–5) & View Score (0–4)",
                labels={"condition": "Condition Rating", "Predicted_Price": "Predicted Price ($)", "view": "View Score"},
                color_discrete_sequence=["#64748B", "#0284C7", "#0F766E", "#D97706", "#DC2626"],
            )
            fig_cv.update_layout(
                height=390,
                plot_bgcolor="#FFFFFF",
                yaxis_tickprefix="$",
                margin=dict(t=50, b=35, l=20, r=20),
            )
            st.plotly_chart(fig_cv, width="stretch")

    # =========================================================================
    # TAB 3: MARKET EXPLORER
    # =========================================================================
    with tab3:
        st.markdown("### Washington Housing Market Explorer")
        scope = st.radio(
            "Market Scope",
            options=[f"Selected City ({selected_city})", "All Washington State"],
            horizontal=True,
        )
        filtered_mkt = (
            market_df[market_df["city"] == selected_city].copy()
            if scope.startswith("Selected")
            else market_df.copy()
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            fig_scat = px.scatter(
                filtered_mkt,
                x="sqft_living",
                y="price",
                color="waterfront",
                color_discrete_map={0: "#0284C7", 1: "#D97706"},
                hover_data=["city", "statezip", "bedrooms", "bathrooms", "yr_built"],
                opacity=0.58,
                title=f"Price vs. Living Area ({scope})",
                labels={"sqft_living": "Living Area (sqft)", "price": "Sale Price ($)", "waterfront": "Waterfront"},
            )
            fig_scat.add_trace(
                go.Scatter(
                    x=[sqft_living],
                    y=[pred_price],
                    mode="markers+text",
                    text=["Your Home"],
                    textposition="top center",
                    marker=dict(color="#DC2626", size=16, symbol="star", line=dict(width=1.5, color="#FFFFFF")),
                    name="Your Configured Home",
                )
            )
            fig_scat.update_layout(
                height=420,
                plot_bgcolor="#FFFFFF",
                yaxis_tickprefix="$",
                margin=dict(t=50, b=35, l=20, r=20),
            )
            st.plotly_chart(fig_scat, width="stretch")

        with m_col2:
            fig_hist = px.histogram(
                filtered_mkt,
                x="price",
                nbins=35,
                title=f"Sale Price Distribution ({scope})",
                labels={"price": "Sale Price ($)"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_hist.add_vline(
                x=float(filtered_mkt["price"].median()),
                line_dash="dot",
                line_color="#0F172A",
                annotation_text=f"Median: ${filtered_mkt['price'].median():,.0f}",
                annotation_position="top right",
            )
            fig_hist.add_vline(
                x=pred_price,
                line_dash="dash",
                line_color="#DC2626",
                annotation_text=f"Your Estimate: ${pred_price:,.0f}",
                annotation_position="top left",
            )
            fig_hist.update_layout(
                height=420,
                plot_bgcolor="#FFFFFF",
                xaxis_tickprefix="$",
                margin=dict(t=50, b=35, l=20, r=20),
            )
            st.plotly_chart(fig_hist, width="stretch")

        # Top Cities Median Price Bar Chart
        city_bar_df = pd.DataFrame(
            [
                {"City": c, **vals}
                for c, vals in metadata["city_stats"].items()
                if vals["count"] >= 15 or c == selected_city
            ]
        ).sort_values("median_price", ascending=True).tail(16)
        city_bar_df["Highlight"] = np.where(city_bar_df["City"] == selected_city, "Selected City", "Other Cities")

        fig_cities = px.bar(
            city_bar_df,
            x="median_price",
            y="City",
            orientation="h",
            color="Highlight",
            color_discrete_map={"Selected City": "#DC2626", "Other Cities": "#0F766E"},
            hover_data=["count", "median_ppsf"],
            title="Median Sale Price Across Major Washington Cities (Selected City Highlighted)",
            labels={"median_price": "Median Sale Price ($)", "count": "Sales Count", "median_ppsf": "Median $/Sqft"},
        )
        fig_cities.update_layout(
            height=460,
            plot_bgcolor="#FFFFFF",
            xaxis_tickprefix="$",
            margin=dict(t=50, b=35, l=20, r=20),
        )
        st.plotly_chart(fig_cities, width="stretch")

    # =========================================================================
    # TAB 4: BATCH SCORING & MODEL CARD
    # =========================================================================
    with tab4:
        st.markdown("### Batch Property Valuation (CSV)")
        st.caption(
            "Upload a CSV containing the 14 required input columns (`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, "
            "`waterfront`, `view`, `condition`, `sqft_above`, `sqft_basement`, `yr_built`, `yr_renovated`, `city`, `statezip`) "
            "to score properties in bulk with calibrated 80% intervals."
        )

        sample_template = market_df[RAW_FEATURE_COLUMNS].head(10).copy()
        b_col_dl, b_col_up = st.columns([1, 2])
        with b_col_dl:
            st.download_button(
                "⬇️ Download 10-Row Sample CSV",
                data=sample_template.to_csv(index=False).encode("utf-8"),
                file_name="sample_properties_to_score.csv",
                mime="text/csv",
                width="stretch",
            )
        with b_col_up:
            uploaded = st.file_uploader("Upload CSV to Score", type=["csv"])

        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols}")
                else:
                    b_pred, b_lo, b_hi = predict_with_interval(model, batch_df, log_q10, log_q90)
                    scored = batch_df.copy()
                    scored["Predicted_Price"] = np.round(b_pred, 0)
                    scored["CI_80_Low"] = np.round(b_lo, 0)
                    scored["CI_80_High"] = np.round(b_hi, 0)
                    scored["Est_Price_Per_Sqft"] = np.round(b_pred / np.maximum(scored["sqft_living"], 1.0), 2)
                    st.success(f"Scored {len(scored):,} properties successfully.")
                    st.dataframe(scored.head(50), width="stretch")
                    st.download_button(
                        "⬇️ Download Scored Predictions CSV",
                        data=scored.to_csv(index=False).encode("utf-8"),
                        file_name="house_price_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as exc:
                st.error(f"Failed to score uploaded CSV: {exc}")

        st.markdown("---")
        st.markdown("### Model Performance & Transparency Card")

        lb_df = pd.DataFrame(metadata["leaderboard"])
        mc1, mc2 = st.columns([1.3, 1.0])
        with mc1:
            st.markdown("#### 5-Fold Stratified Cross-Validation Leaderboard")
            st.dataframe(
                lb_df[["Model", "R2", "RMSE", "MAE", "MedAE", "MAPE", "Within_20pct"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "R2": st.column_config.NumberColumn("R²", format="%.4f"),
                    "RMSE": st.column_config.NumberColumn("RMSE", format="$%,.0f"),
                    "MAE": st.column_config.NumberColumn("MAE", format="$%,.0f"),
                    "MedAE": st.column_config.NumberColumn("MedAE", format="$%,.0f"),
                    "MAPE": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
                    "Within_20pct": st.column_config.NumberColumn("Within ±20%", format="%.1f%%"),
                },
            )

        with mc2:
            shap_imp_df = pd.DataFrame(metadata["global_shap_drivers"]).sort_values(
                "Mean_Abs_Log_SHAP", ascending=True
            )
            fig_imp = px.bar(
                shap_imp_df,
                x="Mean_Abs_Log_SHAP",
                y="Driver",
                orientation="h",
                title="Global Price Driver Importance (Mean |Log SHAP|)",
                labels={"Mean_Abs_Log_SHAP": "Mean |Log-Price Impact|", "Driver": ""},
                color_discrete_sequence=["#0F766E"],
            )
            fig_imp.update_layout(height=360, plot_bgcolor="#FFFFFF", margin=dict(t=45, b=25, l=15, r=15))
            st.plotly_chart(fig_imp, width="stretch")

        audit_items = metadata["cleaning_audit"]
        st.info(
            f"**Training & Audit Summary** (`{metadata['trained_at_utc']}`): "
            f"Raw rows: **{audit_items['raw_rows']:,}** → Removed **{audit_items['zero_or_negative_price_removed']}** zero-price, "
            f"**{audit_items['zero_rooms_or_invalid_sqft_removed']}** zero-room, and "
            f"**{audit_items['price_and_ppsf_anomalies_removed']}** extreme price/sqft anomalies → "
            f"**{audit_items['cleaned_rows']:,}** verified transactions "
            f"({metadata['train_rows']:,} train / {metadata['test_rows']:,} hold-out test)."
        )


if __name__ == "__main__":
    main()
