import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import math

# --- haversine distance (miles)
def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.asin(math.sqrt(a))

LANDMARKS = {
    "downtown":    (40.4406, -79.9959),
    "pitt":        (40.4443, -79.9539),
    "cmu":         (40.4433, -79.9436),
    "strip":       (40.4515, -79.9905),
    "south_side":  (40.4283, -79.9776),
    "shadyside":   (40.4529, -79.9353),
    "north_shore": (40.4467, -80.0108),
}

# derived from lat_squared / lon_squared medians — network centroid
DEFAULT_LAT =  40.445
DEFAULT_LON = -79.958

st.set_page_config(page_title="POGOH Ride Predictor – Analyst", layout="wide")
st.title("POGOH Station-Day Ride Volume Predictor")
st.caption("Analyst Tool — Full Feature Set | All inputs default to training set medians")

# --- load artifacts
@st.cache_resource
def load_artifacts():
    base    = os.path.dirname(__file__)
    model   = joblib.load(os.path.join(base, "artifacts/lr_log_model.pkl"))
    scaler  = joblib.load(os.path.join(base, "artifacts/scaler.pkl"))
    medians = pd.read_csv(os.path.join(base, "artifacts/feature_medians.csv"),
                          index_col=0).squeeze()
    return model, scaler, medians

model, scaler, medians = load_artifacts()
feature_cols = list(medians.index)

# --- identify feature groups by column name pattern
LOG_SUFFIX_FEATURES = [c for c in feature_cols if c.endswith("_log")]

MONTH_DUMMIES = sorted([c for c in feature_cols if c.startswith("start_month_")])
DOW_DUMMIES   = sorted([c for c in feature_cols if c.startswith("dow_")])
ZONE_DUMMIES  = sorted([c for c in feature_cols if c.startswith("spatial_zone_")])
TRACT_DUMMIES = sorted([c for c in feature_cols if c.startswith("tract_number_")])
ALL_DUMMIES   = set(MONTH_DUMMIES + DOW_DUMMIES + ZONE_DUMMIES + TRACT_DUMMIES)

MONTH_MAP  = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
              7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
DOW_MAP    = {0:"Monday",1:"Tuesday",2:"Wednesday",
              3:"Thursday",4:"Friday",5:"Saturday",6:"Sunday"}
ZONE_NUMS  = sorted([int(c.split("_")[-1]) for c in ZONE_DUMMIES])
TRACT_NUMS = sorted([c.split("_")[-1] for c in TRACT_DUMMIES])

# all geographic features are derived from lat/lon — never rendered individually
LAT_LON_DERIVED = set(
    [c for c in feature_cols if c.startswith("dist_")]
  + [c for c in feature_cols if c.startswith("near_")]
  + [c for c in feature_cols if c.startswith("lat_")]
  + [c for c in feature_cols if c.startswith("lon_")]
  + [c for c in feature_cols if c.startswith("radial_")]
)

BINARY_FEATURES = [c for c in feature_cols
                   if c not in ALL_DUMMIES
                   and c not in LAT_LON_DERIVED
                   and medians[c] in [0.0, 1.0]
                   and any(c.startswith(p) for p in
                           ["is_", "near_", "pct_", "station_docks_changed"])]

ALLTIME_FEATURES  = [c for c in feature_cols if c.startswith("all_time_")
                     and c not in ALL_DUMMIES and c not in BINARY_FEATURES]
MONTHLY_FEATURES  = [c for c in feature_cols if c.startswith("monthly_")
                     and c not in ALL_DUMMIES and c not in BINARY_FEATURES]
STATION_FEATURES  = [c for c in feature_cols
                     if any(c.startswith(p) for p in
                            ["station_", "year", "is_weekend"])
                     and c not in ALL_DUMMIES and c not in BINARY_FEATURES
                     and c not in LAT_LON_DERIVED]

# --- initialize inputs from medians
inputs = medians.to_dict()

# --- label cleanup: make raw column names human-readable
def clean_label(col_key):
    label = col_key
    label = label.replace("all_time_", "All-time ")
    label = label.replace("monthly_", "Monthly ")
    label = label.replace("product_name_pct_", "% ")
    label = label.replace("product_name_mjm", "% MJM")
    label = label.replace("pct_", "% ")
    label = label.replace("dist_", "Dist to ")
    label = label.replace("_log", " (raw)")
    label = label.replace("_", " ")
    return label.strip().title()

# --- helper: render a number input, raw -> log1p if needed
def render_input(col_key, label=None):
    label = label or clean_label(col_key)
    default = float(medians.get(col_key, 0))

    if col_key in LOG_SUFFIX_FEATURES:
        raw_default = float(np.expm1(default))
        raw_val = st.number_input(label, min_value=0.0,
                                  value=raw_default, step=max(0.1, round(raw_default * 0.05, 1)),
                                  key=col_key)
        inputs[col_key] = np.log1p(raw_val)
    else:
        step = max(0.01, round(abs(default) * 0.05, 4)) if default != 0 else 0.1
        inputs[col_key] = st.number_input(label, value=default, step=step, key=col_key)

# --- sidebar: categorical selectors + weather
with st.sidebar:
    st.header("Temporal")
    sel_month = st.selectbox("Month", list(MONTH_MAP.keys()),
                             format_func=lambda x: MONTH_MAP[x], index=3)
    if sel_month in [6, 7, 8]:
        st.warning("Summer month (Jun-Aug). Model R-squared degrades to ~0.26 "
                   "in summer — predictions are directional only.")
    sel_dow   = st.selectbox("Day of Week", list(DOW_MAP.keys()),
                             format_func=lambda x: DOW_MAP[x], index=0)
    inputs["is_weekend"] = int(sel_dow in [5, 6])
    st.caption(f"is_weekend set to {inputs['is_weekend']} based on day selection")

    st.header("Location")
    zone_options = [0] + ZONE_NUMS
    sel_zone_tab = st.selectbox("Spatial Zone (K-means cluster)", zone_options, index=0)
    tract_options = ["Other"] + TRACT_NUMS
    sel_tract = st.selectbox("Census Tract", tract_options, index=0)

    st.header("Weather")
    inputs["daily_max_temp"] = st.slider("Daily Max Temp (°F)", 10, 100,
                                          int(medians.get("daily_max_temp", 65)))
    inputs["daily_min_temp"] = st.slider("Daily Min Temp (°F)", 0, 90,
                                          int(medians.get("daily_min_temp", 50)))
    precip_raw = st.number_input("Precipitation (inches)", 0.0, 5.0,
                                  float(np.expm1(medians.get("precip_inches_log", 0))),
                                  step=0.1)
    inputs["precip_inches_log"] = np.log1p(precip_raw)

# encode categorical dummies from sidebar selections
for col in MONTH_DUMMIES:
    inputs[col] = 1 if col == f"start_month_{sel_month}" else 0
for col in DOW_DUMMIES:
    inputs[col] = 1 if col == f"dow_{sel_dow}" else 0
for col in ZONE_DUMMIES:
    inputs[col] = 1 if col == f"spatial_zone_{sel_zone_tab}" else 0
for col in TRACT_DUMMIES:
    inputs[col] = 1 if col == f"tract_number_{sel_tract}" else 0

# --- main tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "All-Time Station Profile",
    "Monthly Station Profile",
    "Geographic Features",
    "Station Characteristics"
])

with tab1:
    st.subheader("All-Time Historical Profile")
    st.caption("Log-suffix features: enter raw values — app applies log1p internally")
    cols = st.columns(3)
    for i, feat in enumerate(ALLTIME_FEATURES):
        with cols[i % 3]:
            render_input(feat)

with tab2:
    st.subheader("Monthly Historical Profile")
    st.caption("Log-suffix features: enter raw values — app applies log1p internally")
    cols = st.columns(3)
    for i, feat in enumerate(MONTHLY_FEATURES):
        with cols[i % 3]:
            render_input(feat)

with tab3:
    st.subheader("Station Location")
    st.caption(
        "All distance features and proximity flags are calculated from lat/lon. "
        "Enter a single coordinate pair — do not input distances independently."
    )
    gc1, gc2 = st.columns(2)
    with gc1:
        station_lat = st.number_input("Latitude",  min_value=40.35, max_value=40.55,
                                       value=DEFAULT_LAT, step=0.0001, format="%.4f")
    with gc2:
        station_lon = st.number_input("Longitude", min_value=-80.10, max_value=-79.85,
                                       value=DEFAULT_LON, step=0.0001, format="%.4f")

    # calculate all distance and derived geo features from lat/lon
    dists = {k: haversine_miles(station_lat, station_lon, lat, lon)
             for k, (lat, lon) in LANDMARKS.items()}

    inputs["dist_downtown"]        = dists["downtown"]
    inputs["dist_pitt"]            = dists["pitt"]
    inputs["dist_cmu"]             = dists["cmu"]
    inputs["dist_strip"]           = dists["strip"]
    inputs["dist_south_side"]      = dists["south_side"]
    inputs["dist_shadyside"]       = dists["shadyside"]
    inputs["dist_north_shore"]     = dists["north_shore"]
    inputs["radial_dist_downtown"] = dists["downtown"]
    inputs["lat_squared"]          = station_lat ** 2
    inputs["lon_squared"]          = station_lon ** 2
    inputs["lat_lon_interaction"]  = station_lat * station_lon
    inputs["near_downtown"]        = int(dists["downtown"]    <= 0.5)
    inputs["near_university"]      = int(min(dists["pitt"], dists["cmu"]) <= 0.5)
    inputs["near_north_shore"]     = int(dists["north_shore"] <= 0.5)

    # show calculated distances so the user can verify the location makes sense
    st.subheader("Calculated Distances")
    dcols = st.columns(4)
    for i, (name, miles) in enumerate(dists.items()):
        with dcols[i % 4]:
            st.metric(f"To {name.replace('_', ' ').title()}", f"{miles:.2f} mi")
    st.caption(
        f"near_downtown={inputs['near_downtown']}  |  "
        f"near_university={inputs['near_university']}  |  "
        f"near_north_shore={inputs['near_north_shore']}"
    )

    st.caption("Spatial Zone is selected in the sidebar — K-means zone cannot be derived from lat/lon without the trained cluster model.")

with tab4:
    st.subheader("Station Characteristics")
    cols = st.columns(2)
    for i, feat in enumerate(STATION_FEATURES):
        if feat in ["is_weekend"]:
            continue  # handled in sidebar
        with cols[i % 2]:
            render_input(feat)
    # binary station indicators
    st.subheader("Station Flags")
    station_binary = [c for c in BINARY_FEATURES if c.startswith("station_")]
    bcols = st.columns(4)
    for i, feat in enumerate(station_binary):
        with bcols[i % 4]:
            inputs[feat] = int(st.checkbox(clean_label(feat),
                                           value=bool(medians.get(feat, 0)),
                                           key=feat))

# --- low-confidence warnings
MJM_MEDIAN = float(medians.get("monthly_product_name_mjm", 0.054))
is_summer   = sel_month in [6, 7, 8]
is_high_mjm = inputs.get("monthly_product_name_mjm", MJM_MEDIAN) > MJM_MEDIAN

if is_summer or is_high_mjm:
    st.divider()
    st.subheader("Low-Confidence Prediction Flags")
    if is_summer:
        st.warning(
            "**Summer month selected.** Model R-squared is ~0.26 for Jun-Aug, "
            "driven by event-driven and casual riders not captured in current features. "
            "Use this prediction as directional guidance only — do not use for "
            "operational decisions without supplementing with qualitative judgment."
        )
    if is_high_mjm:
        st.warning(
            "**High MJM ridership concentration.** Monthly MJM % is above the "
            f"network median of {MJM_MEDIAN:.1%}. Model R-squared for high-MJM "
            "station-days is ~0.17 — predictions for stations serving Mobility "
            "Justice Membership riders are essentially unreliable with the current "
            "feature set. Do not use model output for operational decisions "
            "at these stations."
        )

# --- prediction
st.divider()
if st.button("Predict Daily Rides", type="primary", use_container_width=True):
    try:
        X        = pd.DataFrame([inputs])[feature_cols]
        X_scaled = scaler.transform(X)
        pred_log = model.predict(X_scaled)[0]
        pred_rides = np.expm1(pred_log)

        col_metric, col_context = st.columns([1, 2])
        with col_metric:
            st.metric("Predicted Daily Rides", f"{pred_rides:.1f} rides / day")
        with col_context:
            if pred_rides < 11:
                st.warning("Low-volume prediction (<11 rides/day). "
                           "Model performs poorly in this range — "
                           "use historical averages for this station.")
            elif pred_rides >= 50:
                st.success("High-volume prediction. Model is most reliable here.")
            else:
                st.info("Mid-volume prediction. Model performs reasonably well.")
        st.caption(f"Log-scale prediction: {pred_log:.4f} → expm1 → {pred_rides:.2f} rides")
    except Exception as e:
        st.error(f"Prediction error: {e}")
