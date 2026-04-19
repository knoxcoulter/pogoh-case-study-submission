import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import math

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

DEFAULT_LAT =  40.445
DEFAULT_LON = -79.958

st.set_page_config(page_title="POGOH Growth Insights – Leadership", layout="wide")
st.title("POGOH Network Growth Driver Dashboard")
st.caption("Leadership Tool — Model Insights & New Station Ride Volume Predictor")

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

# --- top 20 feature definitions
# (feature_key, coefficient, display_label, business_explanation)
TOP20 = [
    ("monthly_daily_avg_departures_log",  1.2152,
     "Historical avg daily departures this month",
     "The strongest predictor of future rides. Stations with established high monthly demand continue to attract riders — ridership compounds on itself over time."),

    ("all_time_median_duration",           0.3746,
     "All-time median trip duration (min)",
     "Stations associated with longer trips — trail and leisure stations — generate more total ridership than pure short-haul commuter stops."),

    ("year",                               0.3740,
     "Calendar year",
     "Captures the structural year-over-year growth of the POGOH network. Ridership increases annually as the platform matures, independent of any other factor."),

    ("all_time_origin_entropy",            0.3617,
     "Diversity of stations sending riders here",
     "Stations that receive riders from many different origin stations generate more ridership. Being a well-connected hub that draws from across the network drives demand."),

    ("monthly_total_departures_log",      -0.3336,
     "Total departures this month",
     "Alongside daily average, this captures stations with high total volume but inconsistent daily patterns. Consistent habitual demand outperforms volatile high-volume months."),

    ("daily_max_temp",                     0.3079,
     "Daily max temperature (°F)",
     "Warmer days predict more rides. Temperature is among the most direct environmental levers on daily ridership across the entire network."),

    ("all_time_destination_entropy",      -0.2986,
     "Diversity of destinations riders travel to",
     "Stations where riders consistently travel to the same few destinations — commuter routes to campus or work — generate more ridership than stations with scattered, unpredictable destination patterns."),

    ("dist_strip",                        -0.2588,
     "Distance from Strip District (miles)",
     "Closer proximity to the Strip District predicts higher ridership. The Strip is a high-demand destination and origin along the Allegheny River trail corridor."),

    ("all_time_distinct_accounts",        -0.2316,
     "All-time unique accounts at this station",
     "Stations used habitually by fewer, dedicated riders outperform stations visited by many one-time users. Habitual commuter demand is more predictable and higher-volume than casual occasional usage."),

    ("monthly_total_operational_days",     0.2121,
     "Operational days this month",
     "More days operational naturally predicts more total ridership. Station availability directly limits ride potential for the month."),

    ("monthly_daily_avg_arrivals_log",    -0.2076,
     "Historical avg daily arrivals this month",
     "Stations that receive significantly more bikes than they send out are net arrival sinks. This arrival-heavy imbalance predicts lower departing ride volume."),

    ("start_month_7",                     -0.1817,
     "July indicator",
     "July predicts lower ridership than the January baseline controlling for all other factors — likely reflecting the shift from predictable student commuter patterns to casual summer ridership."),

    ("tract_number_203",                  -0.1761,
     "Located in census tract 203 (Strip District)",
     "Being in the Strip District census tract is associated with lower ridership relative to network average, capturing localized station dynamics distinct from proximity to the Strip itself."),

    ("monthly_distinct_accounts_log",     -0.1738,
     "Distinct accounts this month",
     "Months with many different riders at low individual frequency underperform months with fewer but more habitual users. Consistent per-rider demand drives volume."),

    ("start_month_6",                     -0.1624,
     "June indicator",
     "June predicts lower ridership relative to January, consistent with the early-summer shift away from predictable commuter patterns."),

    ("all_time_total_origins_log",        -0.1609,
     "All-time total distinct origin stations",
     "Stations that have received riders from many different stations in low volumes are less reliable than stations with concentrated, habitual origin patterns."),

    ("dist_cmu",                          -0.1576,
     "Distance from CMU campus (miles)",
     "Closer proximity to CMU predicts higher ridership, reflecting the cycling demand generated by the Carnegie Mellon student and faculty community."),

    ("start_month_5",                     -0.1391,
     "May indicator",
     "May predicts slightly lower ridership than January as the network transitions from spring commuter patterns toward summer casual usage."),

    ("monthly_total_arrivals_log",         0.1371,
     "Total arrivals this month",
     "Stations with high arrival volume also tend to generate high departure volume — active, well-used stations attract rides in both directions."),

    ("tract_number_405",                   0.1347,
     "Located in census tract 405 (Oakland/Pitt/CMU)",
     "Being in the Oakland corridor predicts higher ridership, confirming the short-haul commuter segment anchored by Pitt and CMU as a sustained demand driver in the network."),
]

top20_keys = [t[0] for t in TOP20]

# --- section 1: growth driver insights table
st.header("What Drives Ridership: Top 20 Model Predictors")
st.write(
    "The linear regression model learned the following quantitative levers on "
    "station-day ride volume from 5 years of POGOH ride data. Each row shows one "
    "feature's directional impact on predicted daily rides, holding all else equal."
)

rows = []
for feat, coef, label, explanation in TOP20:
    direction = "↑  More rides" if coef > 0 else "↓  Fewer rides"
    rows.append({
        "Predictor":      label,
        "Direction":      direction,
        "Coefficient":    f"{coef:+.4f}",
        "Business meaning": explanation,
    })

df_top20 = pd.DataFrame(rows)
st.dataframe(
    df_top20,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Predictor":        st.column_config.TextColumn(width="medium"),
        "Direction":        st.column_config.TextColumn(width="small"),
        "Coefficient":      st.column_config.TextColumn(width="small"),
        "Business meaning": st.column_config.TextColumn(width="large"),
    }
)

# --- section 2: prediction tool
st.divider()
st.header("New Station Ride Volume Predictor")
st.write(
    "Adjust any inputs below to profile a hypothetical new station. "
    "Features not shown default to network medians from the training data. "
    "Predictions are in raw daily rides after back-transforming the log-scale model output."
)

# start all inputs from medians
inputs = medians.to_dict()

# zero out all dummy columns — will set from user selectboxes below
MONTH_DUMMIES = [c for c in feature_cols if c.startswith("start_month_")]
DOW_DUMMIES   = [c for c in feature_cols if c.startswith("dow_")]
ZONE_DUMMIES  = [c for c in feature_cols if c.startswith("spatial_zone_")]
TRACT_DUMMIES = [c for c in feature_cols if c.startswith("tract_number_")]

for col in MONTH_DUMMIES + DOW_DUMMIES + ZONE_DUMMIES + TRACT_DUMMIES:
    inputs[col] = 0

MONTH_MAP = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
             7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Historical Demand")

    avg_dep_raw = st.number_input(
        "Historical avg daily departures this month",
        min_value=0.0, max_value=200.0,
        value=float(np.expm1(medians.get("monthly_daily_avg_departures_log", 0))),
        step=1.0,
        help="Strongest predictor. Use median departures for similar existing stations as a starting estimate."
    )
    inputs["monthly_daily_avg_departures_log"] = np.log1p(avg_dep_raw)

    avg_arr_raw = st.number_input(
        "Historical avg daily arrivals this month",
        min_value=0.0, max_value=200.0,
        value=float(np.expm1(medians.get("monthly_daily_avg_arrivals_log", 0))),
        step=1.0
    )
    inputs["monthly_daily_avg_arrivals_log"] = np.log1p(avg_arr_raw)

    total_dep_raw = st.number_input(
        "Total departures this month",
        min_value=0.0, max_value=5000.0,
        value=float(np.expm1(medians.get("monthly_total_departures_log", 0))),
        step=10.0
    )
    inputs["monthly_total_departures_log"] = np.log1p(total_dep_raw)

    total_arr_raw = st.number_input(
        "Total arrivals this month",
        min_value=0.0, max_value=5000.0,
        value=float(np.expm1(medians.get("monthly_total_arrivals_log", 0))),
        step=10.0
    )
    inputs["monthly_total_arrivals_log"] = np.log1p(total_arr_raw)

    distinct_monthly_raw = st.number_input(
        "Distinct accounts this month",
        min_value=0.0, max_value=1000.0,
        value=float(np.expm1(medians.get("monthly_distinct_accounts_log", 0))),
        step=5.0
    )
    inputs["monthly_distinct_accounts_log"] = np.log1p(distinct_monthly_raw)

    inputs["monthly_total_operational_days"] = st.number_input(
        "Operational days this month",
        min_value=0, max_value=365,
        value=int(medians.get("monthly_total_operational_days", 28)),
        step=1
    )

    st.subheader("All-Time Station Profile")

    inputs["all_time_median_duration"] = st.number_input(
        "All-time median trip duration (min)",
        min_value=0.0, max_value=120.0,
        value=float(medians.get("all_time_median_duration", 15.0)),
        step=0.5,
        help="Higher values indicate trail/leisure stations. Positive predictor."
    )

    inputs["all_time_distinct_accounts"] = st.number_input(
        "All-time unique accounts",
        min_value=0.0, max_value=10000.0,
        value=float(medians.get("all_time_distinct_accounts", 500.0)),
        step=10.0,
        help="Negative predictor — fewer habitual riders outperform many casual visitors."
    )

    total_origins_raw = st.number_input(
        "All-time total distinct origin stations",
        min_value=0.0, max_value=60.0,
        value=float(np.expm1(medians.get("all_time_total_origins_log", 0))),
        step=1.0
    )
    inputs["all_time_total_origins_log"] = np.log1p(total_origins_raw)

with col_right:
    st.subheader("Network Connectivity")

    inputs["all_time_origin_entropy"] = st.number_input(
        "Origin entropy — diversity of stations sending riders here",
        min_value=0.0, max_value=5.0,
        value=float(medians.get("all_time_origin_entropy", 2.0)),
        step=0.05,
        help="Positive predictor. Higher = riders arrive from more diverse origins."
    )

    inputs["all_time_destination_entropy"] = st.number_input(
        "Destination entropy — diversity of where riders travel to",
        min_value=0.0, max_value=5.0,
        value=float(medians.get("all_time_destination_entropy", 2.0)),
        step=0.05,
        help="Negative predictor. Lower = concentrated destination patterns (commuter routes) predict more rides."
    )

    st.subheader("Geographic")
    st.caption("Enter station coordinates — all distances are calculated automatically.")

    gc1, gc2 = st.columns(2)
    with gc1:
        station_lat = st.number_input("Latitude",  min_value=40.35, max_value=40.55,
                                       value=DEFAULT_LAT, step=0.0001, format="%.4f")
    with gc2:
        station_lon = st.number_input("Longitude", min_value=-80.10, max_value=-79.85,
                                       value=DEFAULT_LON, step=0.0001, format="%.4f")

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

    dcols = st.columns(4)
    for i, (name, miles) in enumerate(dists.items()):
        with dcols[i % 4]:
            st.metric(f"To {name.replace('_', ' ').title()}", f"{miles:.2f} mi")

    # census tract selectbox — encodes tract_number_203 and tract_number_405
    tract_options = {
        "Other (use network median)": None,
        "203 — Strip District":        203,
        "405 — Oakland / Pitt / CMU":  405,
    }
    sel_tract_label = st.selectbox("Census Tract", list(tract_options.keys()))
    sel_tract_num   = tract_options[sel_tract_label]

    for col in TRACT_DUMMIES:
        tract_suffix = col.split("_")[-1]
        inputs[col] = 1 if str(sel_tract_num) == tract_suffix else 0

    st.subheader("Temporal")

    inputs["year"] = st.number_input(
        "Year",
        min_value=2022, max_value=2030,
        value=int(medians.get("year", 2025)),
        step=1,
        help="Positive predictor — later years predict higher rides due to network growth."
    )

    inputs["daily_max_temp"] = st.slider(
        "Daily max temperature (°F)",
        min_value=10, max_value=100,
        value=int(medians.get("daily_max_temp", 65)),
        help="Positive predictor — warmer days predict more rides."
    )

    # month selectbox — encodes start_month_5, _6, _7 (and others if selected)
    sel_month = st.selectbox(
        "Month",
        list(MONTH_MAP.keys()),
        format_func=lambda x: MONTH_MAP[x],
        index=3,  # default April
        help="May, June, July have negative coefficients relative to January baseline."
    )
    for col in MONTH_DUMMIES:
        inputs[col] = 1 if col == f"start_month_{sel_month}" else 0

    st.subheader("Equity / MJM")
    MJM_MEDIAN = float(medians.get("monthly_product_name_mjm", 0.054))
    mjm_pct = st.number_input(
        "Estimated MJM % of ridership at this station",
        min_value=0.0, max_value=1.0,
        value=MJM_MEDIAN,
        step=0.01,
        help=f"Network median is {MJM_MEDIAN:.1%}. Above this threshold triggers a "
             "low-confidence warning. Also used as a feature input to the model."
    )
    inputs["monthly_product_name_mjm"] = mjm_pct
    inputs["all_time_product_name_mjm"] = mjm_pct  # use same value as proxy

# --- low-confidence warnings
MJM_MEDIAN  = float(medians.get("monthly_product_name_mjm", 0.054))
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
            "**High MJM ridership concentration.** MJM % entered is above the "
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
        X          = pd.DataFrame([inputs])[feature_cols]
        X_scaled   = scaler.transform(X)
        pred_log   = model.predict(X_scaled)[0]
        pred_rides = np.expm1(pred_log)

        col_metric, col_context = st.columns([1, 2])
        with col_metric:
            st.metric("Predicted Daily Rides", f"{pred_rides:.1f} rides / day")
        with col_context:
            if pred_rides < 11:
                st.warning(
                    "Low-volume prediction (<11 rides/day). "
                    "Model accuracy is poor in this range — "
                    "use historical averages for this station instead."
                )
            elif pred_rides >= 50:
                st.success("High-volume prediction. Model is most reliable in this range.")
            else:
                st.info("Mid-volume prediction. Model performs reasonably well in this range.")

        st.caption(f"Log-scale prediction: {pred_log:.4f} → expm1 → {pred_rides:.2f} rides/day")
        st.caption("All features not shown above are held at training set medians.")

    except Exception as e:
        st.error(f"Prediction error: {e}")
