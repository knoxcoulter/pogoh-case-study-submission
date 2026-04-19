# POGOH Ride Volume Predictor — Deployment

Two Streamlit apps that serve predictions from the trained linear regression model.
Both apps are prediction-only — no model training happens here.

---

## Apps

### `full_prediction_ui.py` — Analyst Tool
Full feature set. All 120+ model inputs are exposed across four tabs:
- **All-Time Station Profile** — historical station-level aggregates
- **Monthly Station Profile** — station-by-month seasonal aggregates
- **Geographic Features** — landmark distances, proximity flags, spatial zone
- **Station Characteristics** — docks, income, indicators

Categorical features (month, day of week, spatial zone, census tract) are handled
via selectboxes in the sidebar and encoded to dummy variables internally before prediction.
All inputs default to training set medians. Intended for analysts running hypothetical
station scenarios with full feature control.

### `limited_prediction_ui.py` — Leadership Tool
Two-section app:
1. **Growth Driver Insights table** — top 20 model coefficients with plain-language
   business explanations of what each predictor means for ridership
2. **New Station Predictor** — input widgets for only the top 20 features;
   all other features held at training medians

Intended for leadership and non-technical stakeholders who need ride volume projections
for candidate station locations and a plain-English view of what drives ridership.

---

## Setup

### Prerequisites
```
pip install -r requirements.txt
```
Contains streamlit and all required packages to run the `deploy_model.ipynb` final model training notebook.

### Generate model artifacts
Before launching either app, run the `deployment/deploy_model.ipynb`.
It writes four files to `deployment/artifacts/`:

```python
import joblib, os
os.makedirs('../deployment/artifacts', exist_ok=True)
joblib.dump(lr_log,  '../deployment/artifacts/lr_log_model.pkl')
joblib.dump(scaler,  '../deployment/artifacts/scaler.pkl')
X_train.median().to_csv('../deployment/artifacts/feature_medians.csv', header=True)
```

These artifacts must be regenerated any time the model is retrained or feature
engineering changes.

### Launch
```bash
# from the project root
streamlit run deployment/full_prediction_ui.py
streamlit run deployment/limited_prediction_ui.py
```

---

## Artifacts

| File | Contents | Regenerate when |
|---|---|---|
| `artifacts/lr_log_model.pkl` | Trained LinearRegression object | Model retrained |
| `artifacts/scaler.pkl` | Fitted StandardScaler | Feature set or training data changes |
| `artifacts/feature_medians.csv` | Median of every X_train column | Feature engineering changes |

**All three files must stay in sync.** If you retrain the model, regenerate all three.
A scaler fit on old data applied to a new model will produce garbage predictions.

---

## How predictions work

Both apps follow the same pipeline:

```
user inputs
    → fill non-input features with training medians
    → encode categorical selectboxes to dummy columns
    → log-transform any _log-suffix features (user enters raw, app applies log1p)
    → assemble DataFrame in exact feature_cols order
    → StandardScaler.transform()
    → lr_log.predict()
    → np.expm1() to back-transform log-rides to raw rides
    → display
```

The scaler and feature column order are both derived from training data.
**Never reorder columns or re-fit the scaler independently of the model.**

---

## Feature handling reference

### Log-suffix features
Features ending in `_log` were log1p-transformed during feature engineering.
Both apps detect these by suffix and handle them automatically:
- Users input raw values (e.g., "avg daily departures: 25")
- App applies `np.log1p()` before passing to the scaler
- This matches the transformation applied during training

### Categorical dummies
One-hot encoded features (month, day of week, spatial zone, census tract) are
handled via selectboxes. The reference categories (January, Monday, zone 0) are
encoded by setting all dummies in that group to 0 — consistent with `drop_first=True`
used during training.

### Binary flags
`near_*` and `station_docks_changed_ind` are rendered as checkboxes.
`is_weekend` is derived automatically from the day-of-week selectbox.

---

## Maintenance

### Monthly model retraining
After adding the most up-to-date all time ride data either as a `.csv` 
in `data/raw/` as the root `README.md` explains,
or connecting the upstream to a relational database, and running 
the `data_preparation/create_dataset.ipynb` to create updated `pogoh_train.csv` and `pogoh_test.csv`,
execute the monthly retraining run:
1. Re-run `deployment/deploy_model.ipynb` top to bottom
2. Replace the three files in `deployment/artifacts/` - this is done in the re-run of `deploy_model.ipynb`.
3. Restart the Streamlit app (it caches artifacts with `@st.cache_resource` —
   a restart clears the cache and loads the new model)

### Adding new features
If new features are added to the model:
1. Add the feature to `X_train` in `deploy_model.ipynb` and retrain
2. Regenerate all three artifacts
3. The analyst app (`full_prediction_ui.py`) will pick up new features automatically
   via the dynamic feature group detection — no code changes needed for most features
4. The leadership app (`limited_prediction_ui.py`) has hardcoded top-20 definitions
   in the `TOP20` list — update this list if the top 20 changes after retraining

### Updating the top-20 table in the leadership app
The `TOP20` list in `limited_prediction_ui.py` is hardcoded with feature names,
coefficients, and business explanations. After retraining:
1. Re-run `deployment/deploy_model.ipynb` and check the coefficient output cell for updated rankings
2. Update `TOP20` in `limited_prediction_ui.py` to reflect the new top 20
3. Update coefficients and any business explanations that change in meaning

### Low-confidence prediction warnings
Both apps warn users when predictions fall below 11 rides/day (negative R-squared
on test data in this subsegment). If the model's low-volume performance improves
with additional training data, update the `pred_rides < 11` threshold accordingly.

---

## Known limitations

- **Summer predictions**: Model R-squared degrades to ~0.26 in summer months due
  to event-driven casual ridership not captured in current features. Summer outputs
  should be treated as directional only.
- **High-MJM stations**: Stations with above-median MJM ridership concentration
  have R-squared of ~0.17. Do not use model predictions for operational decisions
  at these stations until MJM-specific feature engineering is complete.
- **Low-volume stations**: Predictions below ~11 rides/day have negative R-squared.
  Both apps surface a warning; fallback to historical averages is recommended.
- **New stations**: Stations with no ride history have no observed values for the
  historical demand features that dominate the model. Use median defaults as a
  rough estimate and treat the output as speculative until 6-12 months of history
  accumulates.
