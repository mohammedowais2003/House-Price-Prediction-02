import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @keyframes floatGlow {
            0%, 100% { transform: translateY(0px); opacity: 0.65; }
            50% { transform: translateY(-8px); opacity: 0.95; }
        }
        .stApp {
            background:
                radial-gradient(circle at 12% 15%, rgba(99, 102, 241, 0.22), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.18), transparent 38%),
                radial-gradient(circle at 50% 100%, rgba(168, 85, 247, 0.16), transparent 45%),
                linear-gradient(135deg, #070b16 0%, #0f172a 55%, #111827 100%);
            color: #e2e8f0;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .glass-hero {
            background: rgba(15, 23, 42, 0.68);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 22px;
            padding: 22px 26px;
            margin-bottom: 18px;
            box-shadow: 0 20px 50px rgba(2, 6, 23, 0.55);
            animation: floatGlow 7s ease-in-out infinite;
        }
        .glass-hero h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            background: linear-gradient(90deg, #f8fafc, #93c5fd, #c4b5fd);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .glass-hero p {
            margin: 6px 0 0;
            color: #94a3b8;
            font-size: 0.96rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 42, 0.64);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 20px !important;
            padding: 16px 20px;
            box-shadow: 0 14px 36px rgba(2, 6, 23, 0.45);
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: 1.5fr repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 14px;
        }
        .kpi-tile {
            background: rgba(30, 41, 59, 0.62);
            border: 1px solid rgba(129, 140, 248, 0.26);
            border-radius: 16px;
            padding: 14px 16px;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .kpi-tile:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.55);
        }
        .kpi-tile.hero-price {
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.34), rgba(14, 165, 233, 0.22));
            border: 1px solid rgba(125, 211, 252, 0.45);
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #f8fafc;
        }
        .note-banner {
            background: rgba(30, 41, 59, 0.55);
            border-left: 4px solid #38bdf8;
            border-radius: 12px;
            padding: 12px 16px;
            color: #cbd5e1;
            font-size: 0.92rem;
            margin-bottom: 16px;
        }
        div[data-testid="stPlotlyChart"] {
            background: rgba(15, 23, 42, 0.64);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 20px;
            padding: 10px 12px 4px;
            margin-bottom: 14px;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.4);
        }
        @media (max-width: 980px) {
            .kpi-grid { grid-template-columns: repeat(2, 1fr); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train():
    # 1. Load & clean dataset
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy().dropna().drop_duplicates()
    df = df[df["MedHouseVal"] < 5.0]

    # 2. Independent (X) and dependent (y) variables
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]
    feature_cols = list(X.columns)

    # 3. Train/test split & scaling (fit only on X_train to avoid leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Models
    lr_model = LinearRegression().fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)

    rf_model = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    return feature_cols, y_test, scaler, lr_model, lr_pred, rf_model, rf_pred


feature_cols, y_test, scaler, lr_model, lr_pred, rf_model, rf_pred = load_and_train()

st.markdown(
    """
    <div class="glass-hero">
        <h1>AI House Price Predictor</h1>
        <p>California Housing ML Dashboard — Linear Regression (scaled, default) with Random Forest comparison &amp; interactive Plotly telemetry.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([2, 1])
with top_left:
    model_type = st.selectbox(
        "Active Model",
        ["Linear Regression (Required)", "Random Forest (Comparison)"],
        index=0,
    )
with top_right:
    st.markdown(
        '<div style="padding-top: 28px; color: #94a3b8; font-size: 0.88rem;">Dataset: Cleaned California Housing (&lt; $500k cap)</div>',
        unsafe_allow_html=True,
    )

if model_type == "Random Forest (Comparison)":
    y_hat = rf_pred
    note = (
        "Accuracy Evaluation (High): Random Forest captures non-linear location and "
        "feature interactions, typically reaching ~80%+ R² with lower MAE than Linear Regression."
    )
else:
    y_hat = lr_pred
    note = (
        "Accuracy Evaluation (Moderate): Linear Regression fits a straight hyperplane and "
        "typically explains ~58-60% of variance; larger errors appear on coastal/non-linear blocks."
    )

mae = float(mean_absolute_error(y_test, y_hat))
mse = float(mean_squared_error(y_test, y_hat))
rmse = float(np.sqrt(mse))
r2 = float(r2_score(y_test, y_hat))

left, right = st.columns([1.05, 2.15], gap="large")

with left:
    with st.container(border=True):
        st.subheader("Property Parameters")
        med_inc = st.slider("Median Income ($10k)", 0.5, 15.0, 5.5, 0.1)
        house_age = st.slider("House Age (Years)", 1, 52, 20, 1)
        ave_rooms = st.slider("Average Rooms", 1.0, 12.0, 6.0, 0.1)
        ave_bedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.1, 0.1)
        population = st.slider("Block Population", 50, 5000, 1200, 50)
        ave_occup = st.slider("Avg Occupancy", 1.0, 6.0, 2.8, 0.1)
        latitude = st.slider("Latitude", 32.5, 42.0, 34.05, 0.05)
        longitude = st.slider("Longitude", -124.3, -114.3, -118.24, 0.05)

row = pd.DataFrame(
    [
        {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
    ]
)[feature_cols]

if model_type == "Random Forest (Comparison)":
    pred_price = float(rf_model.predict(row)[0] * 100_000)
else:
    pred_price = float(lr_model.predict(scaler.transform(row))[0] * 100_000)

with right:
    kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-tile hero-price">'
        '<div class="kpi-label">Estimated Market Value</div>'
        f'<div class="kpi-value">${pred_price:,.0f}</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">R² Score</div>'
        f'<div class="kpi-value">{r2 * 100:.2f}%</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">MAE</div>'
        f'<div class="kpi-value">${mae * 100_000:,.0f}</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">MSE</div>'
        f'<div class="kpi-value">{mse:.4f}</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">RMSE</div>'
        f'<div class="kpi-value">${rmse * 100_000:,.0f}</div>'
        '</div>'
        '</div>'
        f'<div class="note-banner">{note}</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_test), size=400, replace=False)
    actual = y_test.values[idx] * 100_000
    pred = y_hat[idx] * 100_000

    transparent_bg = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.35)",
        font=dict(color="#e2e8f0"),
    )

    scatter = go.Figure()
    scatter.add_trace(
        go.Scatter(
            x=actual,
            y=pred,
            mode="markers",
            name="Houses",
            marker=dict(color="#818cf8", size=7, opacity=0.75),
            hovertemplate="<b>Actual:</b> $%{x:,.0f}<br><b>Predicted:</b> $%{y:,.0f}<extra></extra>",
        )
    )
    lims = [float(min(actual.min(), pred.min())), float(max(actual.max(), pred.max()))]
    scatter.add_trace(
        go.Scatter(
            x=lims,
            y=lims,
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#38bdf8", dash="dash", width=2),
        )
    )
    scatter.update_layout(
        title=f"Actual vs. Predicted ($) — {model_type}",
        template="plotly_dark",
        xaxis_title="Actual ($)",
        yaxis_title="Predicted ($)",
        height=340,
        **transparent_bg,
    )
    st.plotly_chart(scatter, use_container_width=True)

    if model_type == "Random Forest (Comparison)":
        raw = rf_model.feature_importances_ * 100
        imp_title = "Feature Importance (%) — Random Forest"
        imp_x = "Importance (%)"
    else:
        raw = lr_model.coef_
        imp_title = "Standardized Coefficients — Linear Regression"
        imp_x = "Coefficient ($100k per 1 SD)"

    order = np.argsort(np.abs(raw))
    imp = go.Figure(
        go.Bar(
            x=raw[order],
            y=[feature_cols[i] for i in order],
            orientation="h",
            marker=dict(color="#38bdf8"),
        )
    )
    imp.update_layout(
        title=imp_title,
        template="plotly_dark",
        xaxis_title=imp_x,
        height=340,
        **transparent_bg,
    )
    st.plotly_chart(imp, use_container_width=True)

    errors = (y_test.values - y_hat) * 100_000
    hist = go.Figure(
        go.Histogram(x=errors, nbinsx=45, marker=dict(color="#a78bfa"))
    )
    hist.add_vline(x=0, line_dash="dash", line_color="#34d399")
    hist.update_layout(
        title=f"Error Distribution (Actual - Predicted $) — {model_type}",
        template="plotly_dark",
        xaxis_title="Error ($)",
        yaxis_title="Count",
        height=300,
        **transparent_bg,
    )
    st.plotly_chart(hist, use_container_width=True)
