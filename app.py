from pathlib import Path
import json
from urllib.request import urlopen

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Oklahoma Drought Forecast Explorer", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
GEO = ROOT / "data" / "geographic" / "oklahoma_counties.geojson"


@st.cache_data
def load_data(history_stamp, forecast_stamp):
    history = pd.read_csv(DATA / "drought_history.csv", dtype={"fips": str}, parse_dates=["date"])
    forecast = pd.read_csv(DATA / "drought_forecast.csv", dtype={"fips": str},
                           parse_dates=["date", "target_date"])
    for df in (history, forecast):
        df["fips"] = df["fips"].str.zfill(5)
    forecast["predicted_change"] = forecast["pred_lr_climate"] - forecast["dsci"]
    return history, forecast


@st.cache_data
def load_geometry():
    if GEO.exists():
        with GEO.open(encoding="utf-8") as f:
            geo = json.load(f)
    else:
        # Geographic boundaries only; no live climate or drought API calls.
        url = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
        with urlopen(url, timeout=30) as response:
            geo = json.load(response)
    features = [f for f in geo["features"] if str(f["id"]).startswith("40")]
    return {"type": "FeatureCollection", "features": features}


st.title("Oklahoma Drought Forecast Explorer")
st.caption("County-level drought analysis | One-week-ahead forecasting | ACIS and U.S. Drought Monitor")

try:
    history, forecast = load_data(
        (DATA / "drought_history.csv").stat().st_mtime_ns,
        (DATA / "drought_forecast.csv").stat().st_mtime_ns,
    )
    assert len(forecast) == forecast["fips"].nunique() == 77, "Expected 77 unique counties."
    assert forecast["date"].nunique() == forecast["target_date"].nunique() == 1, "Expected a single forecast week."
    assert (forecast["target_date"] - forecast["date"]).eq(pd.Timedelta(days=7)).all(), "Expected a seven-day forecast horizon."
    assert forecast[["dsci", "pred_naive", "pred_lr_climate"]].apply(lambda x: x.between(0, 500)).all().all(), "Invalid DSCI values."
    assert set(forecast["fips"]) == set(history["fips"]), "History and forecast county IDs do not match."
except (OSError, ValueError, KeyError, AssertionError) as e:
    st.error(f"Cannot load the project data: {e}")
    st.info("Place the saved drought_history.csv and drought_forecast.csv in data/processed/ next to app.py.")
    st.stop()

observed_date = forecast["date"].iloc[0]
target_date = forecast["target_date"].iloc[0]
st.caption(f"Observation date: {observed_date:%B %d, %Y}  |  Forecast target: {target_date:%B %d, %Y}  |  Saved data snapshot (not a live feed)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Counties", len(forecast))
k2.metric("Mean observed DSCI", f"{forecast['dsci'].mean():.1f}")
k3.metric("Mean ML forecast", f"{forecast['pred_lr_climate'].mean():.1f}")
k4.metric("Mean ML change", f"{forecast['predicted_change'].mean():+.2f}")
st.caption("Means give equal weight to each county. DSCI ranges from 0 (no drought) to 500 (maximum intensity).")

map_tab, county_tab, model_tab = st.tabs(["Drought Map", "County Analysis", "Model Performance"])

with map_tab:
    st.subheader("County-level drought conditions")
    layers = {
        "Observed DSCI": "dsci",
        "Naive forecast": "pred_naive",
        "ML forecast (LR Climate)": "pred_lr_climate",
        "ML predicted change": "predicted_change",
    }
    layer = st.radio("Map layer", list(layers), horizontal=True)
    field = layers[layer]
    labels = {
        "dsci": "Observed DSCI", "pred_naive": "Naive forecast",
        "pred_lr_climate": "ML forecast", "predicted_change": "ML change",
    }
    change = field == "predicted_change"
    limit = max(1.0, forecast["predicted_change"].abs().max())
    try:
        geo = load_geometry()
        assert set(forecast["fips"]) == {str(f["id"]) for f in geo["features"]}, "County boundary IDs do not match the forecasts."
        fig = px.choropleth(
            forecast, geojson=geo, locations="fips", color=field,
            featureidkey="id", hover_name="county",
            hover_data={"fips": False, **{col: ":.2f" for col in labels}},
            labels=labels,
            color_continuous_scale="RdYlGn_r" if change else "YlOrRd",
            range_color=(-limit, limit) if change else (0, 500),
        )
        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_traces(marker_line_width=0.5, marker_line_color="#666666")
        fig.update_layout(height=510, margin=dict(l=0, r=0, t=10, b=0),
                          coloraxis_colorbar_title="Change" if change else "DSCI")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"County map unavailable: {e}")
        st.caption("Save the Oklahoma GeoJSON in data/geographic/oklahoma_counties.geojson to use the map offline.")
    if change:
        st.caption("Negative = predicted improvement; positive = predicted worsening. Small changes are not necessarily meaningful.")
    else:
        st.caption("The fixed 0–500 scale allows direct comparison of observed and forecast maps.")
    st.caption("Naive is the primary model by historical MAE. LR Climate is an alternative with lower historical RMSE; these are point forecasts, not confidence intervals.")
    st.dataframe(forecast[["county", "dsci", "pred_naive", "pred_lr_climate", "predicted_change"]]
                 .rename(columns={"county": "County", **labels}).round(2), hide_index=True, use_container_width=True)
    st.download_button("Download forecast CSV", forecast.to_csv(index=False), "drought_forecast.csv", "text/csv")

with county_tab:
    st.subheader("Explore individual counties")
    left, right = st.columns(2)
    county = left.selectbox("County", sorted(forecast["county"].unique()))
    period = right.selectbox("History period", ["Last year", "Last 3 years", "Last 5 years", "All available"], index=1)
    current = forecast.loc[forecast["county"] == county].iloc[0]
    county_history = history.loc[(history["fips"] == current["fips"]) & (history["date"] <= observed_date)].sort_values("date")
    years = {"Last year": 1, "Last 3 years": 3, "Last 5 years": 5}
    if period in years:
        county_history = county_history.loc[county_history["date"] >= observed_date - pd.DateOffset(years=years[period])]
    a, b, c = st.columns(3)
    a.metric("Observed DSCI", f"{current['dsci']:.1f}")
    b.metric("Naive forecast", f"{current['pred_naive']:.1f}")
    c.metric("ML forecast", f"{current['pred_lr_climate']:.2f}", f"{current['predicted_change']:+.2f} DSCI", delta_color="inverse")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=county_history["date"], y=county_history["dsci"], name="Observed DSCI", mode="lines", line=dict(color="#334155")))
    for label, field, color in [("Naive forecast", "pred_naive", "#2563eb"), ("LR Climate forecast", "pred_lr_climate", "#ea580c")]:
        fig.add_trace(go.Scatter(x=[observed_date, target_date], y=[current["dsci"], current[field]], name=label,
                                 mode="lines+markers", line=dict(color=color, dash="dash")))
    fig.update_layout(title=f"Historical DSCI and next-week forecast — {county}", yaxis_title="DSCI", xaxis_title="Date", yaxis_range=[0, 500], height=420, hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Dashed segments show predictions for the target date, not actual observations.")
    climate_left, climate_right = st.columns(2)
    climate_left.plotly_chart(px.line(county_history, x="date", y="prcp_30d", title="30-day accumulated precipitation", labels={"date": "Date", "prcp_30d": "Precipitation (inches)"}), use_container_width=True)
    climate_right.plotly_chart(px.line(county_history, x="date", y="tmax_30d", title="30-day mean daily maximum temperature", labels={"date": "Date", "tmax_30d": "Temperature (°F)"}), use_container_width=True)

# Recorded notebook evaluation results, not calculated from the refitted model.
validation = pd.DataFrame([
    ("Naive", 14.6361, 32.8009, .9540),
    ("LR History", 17.2757, 31.9683, .9563),
    ("LR Climate", 17.2281, 31.6087, .9572),
    ("HistGradientBoosting", 15.3626, 31.7521, .9569),
    ("XGBoost", 15.7351, 32.3018, .9554),
], columns=["Model", "MAE", "RMSE", "R2"])
benchmark = pd.DataFrame([
    ("Naive", 15.4345, 33.2599, .9409),
    ("LR History", 17.6715, 32.1798, .9447),
    ("LR Climate", 17.6683, 31.6581, .9465),
    ("HistGradientBoosting", 16.6870, 32.5568, .9434),
], columns=validation.columns)

with model_tab:
    st.subheader("Historical forecast evaluation")
    split = st.radio("Evaluation period", ["Benchmark (2023–Nov 2026)", "Validation (2020–2022)"], horizontal=True)
    scores = benchmark if split.startswith("Benchmark") else validation
    metric = st.radio("Metric", ["MAE", "RMSE", "R2"], horizontal=True)
    fig = px.bar(scores, x="Model", y=metric, text_auto=".4f", title=f"Model comparison — {metric}")
    fig.update_layout(height=380, xaxis_title=None, yaxis_title=metric)
    if metric == "R2":
        fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(scores.round(4), hide_index=True, use_container_width=True)
    st.markdown("**Naive:** lowest MAE. **LR Climate:** lowest RMSE and highest R². XGBoost was evaluated on validation only.")
    st.markdown("#### Conditional errors on the historical benchmark")
    conditional = pd.DataFrame([
        ("Improving", 2727, 45.21, 42.61, 42.62, 43.50),
        ("Unchanged", 9616, 0.00, 4.49, 4.98, 2.63),
        ("Worsening", 3288, 35.88, 35.54, 34.09, 35.57),
    ], columns=["Actual condition", "Observations", "Naive MAE", "LR History MAE", "LR Climate MAE", "HGB MAE"])
    st.dataframe(conditional, hide_index=True, use_container_width=True)
    st.caption("Groups are based on actual future changes, known only retrospectively; they are not a model-selection rule for future forecasts.")
    st.markdown("#### Evaluation limitations")
    st.write("The benchmark was previously inspected, so it is a retrospective comparison rather than an untouched test. These metrics are recorded from the notebook before final retraining. The refitted LR Climate model must be evaluated on new observations; its accuracy is not established by these historical scores.")

st.divider()
st.caption("Sources: U.S. Drought Monitor (DSCI), RCC ACIS GridData (precipitation and maximum temperature), Plotly county boundaries. This dashboard presents a saved research snapshot, not an official drought outlook.")
