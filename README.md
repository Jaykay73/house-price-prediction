# Washington State House Price Prediction & Valuation Studio

An end-to-end residential real estate valuation pipeline, interactive Streamlit Valuation Studio, and mobile ONNX + AetherML Android deployment trained on Washington State housing transactions (`data.csv`).

## Key Highlights

- **Principled Data Audit & Cleaning**: Audits 4,600 raw transactions, identifying 49 zero-price entries, 2 zero-room anomalies, 195 inconsistent `yr_renovated <= yr_built` records, and 12 extreme price/sqft data-entry anomalies (e.g., `$26.59M` for 1,180 sqft in Kent), yielding **4,537 verified transactions**.
- **Leakage-Free Feature & Target Pipeline (`src/features.py`)**: Shared `FeatureEngineer`, `RobustScaler`, cross-fitted `TargetEncoder`, and `OneHotEncoder` inside `TransformedTargetRegressor(log1p / expm1)` so training and inference share identical logic.
- **Champion Model (`Stacking Ensemble`)**: Selected via 5-fold price-decile stratified CV over 8 model families + Optuna-tuned LightGBM, XGBoost, and CatBoost.
  - **Hold-Out Test $R^2$**: `0.8479`
  - **Hold-Out Test RMSE**: `$132,509`
  - **Hold-Out Test MAE**: `$77,551`
  - **Hold-Out Test Median Error (MedAE)**: `$46,005`
  - **Hold-Out Test MAPE**: `14.56%` (`79.1%` of predictions within ±20%)
  - **Calibrated 80% Conformal Interval Coverage**: `81.6%` on the untouched test set (`test.csv`, 908 rows)
- **Interactive Streamlit Valuation Studio (`app.py`)**:
  - **Instant Valuation & Drivers**: Real-time price prediction, 80% confidence range, $/sqft, local TreeSHAP dollar-impact waterfall chart, and Top 6 Comparable Sales ("Comps").
  - **What-If Simulator**: Interactive renovation/upgrade ROI calculator and living-area/condition sensitivity curves.
  - **Market Explorer**: Interactive city and statewide scatter, price distribution, and city comparison visualizations.
  - **Batch Scoring & Model Card**: Bulk CSV scoring (works directly with `test.csv`) with downloadable 80% intervals and full model leaderboard/audit transparency.
- **Mobile ONNX + AetherML Deployment (`export_onnx.py` + `mobile_app.py`)**:
  - Self-contained ONNX pipeline (`artifacts/house_price_mobile.onnx`, **287.5 KB**) baking `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `Stacking (GBR + Ridge)`, and `Exp -> Sub(1.0)` dollar output into one graph (`R² = 0.8456`, `0.321 ms` single-row CPU latency, `0.00003%` median parity difference vs. scikit-learn).
  - Declarative Aether Mobile app spec (`mobile_app.py`) verified against `android-0.8` (`aether check mobile_app.py` — `3/3` desktop reference examples passed) for offline Android inference and benchmarking via QR code (`aether serve mobile_app.py`).

## Project Structure

```text
├── data.csv                              # Raw housing dataset (4,600 rows, 18 columns)
├── data.dat                              # Original raw data archive
├── output.csv                            # Reference output dataset
├── test.csv                              # Exact 20% stratified hold-out test set (908 rows)
├── house_price_prediction.ipynb          # Executed EDA, training, tuning, SHAP & export notebook
├── app.py                                # Modern 4-tab Streamlit Valuation Studio
├── export_onnx.py                        # Mobile-compatible ONNX pipeline trainer & exporter
├── mobile_app.py                         # Aether Mobile app spec for offline Android testing
├── src/
│   ├── __init__.py
│   └── features.py                       # Shared cleaning, FeatureEngineer, preprocessor & SHAP grouping
├── artifacts/
│   ├── house_price_model.joblib          # Fitted Champion Stacking Ensemble pipeline
│   ├── shap_explainer_model.joblib       # Fitted LightGBM TreeSHAP explainer bundle
│   ├── model_metadata.json               # CV/test metrics, conformal quantiles, city/ZIP stats
│   ├── cleaned_market_data.csv           # Cleaned reference sales for Comps & Market Explorer
│   ├── house_price_mobile.onnx           # Self-contained mobile ONNX model (287.5 KB)
│   └── house_price_mobile_meta.json      # ONNX tensor schema, parity metrics & reference examples
├── .streamlit/
│   └── config.toml                       # Light architectural Streamlit theme
├── .gitignore
└── requirements.txt
```

## Quickstart

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Re-run the training notebook or ONNX exporter**:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace house_price_prediction.ipynb
   python export_onnx.py
   ```

3. **Launch the Streamlit Valuation Studio**:
   ```bash
   streamlit run app.py
   ```
   *(Upload `test.csv` in the **Batch Scoring & Model Card** tab to evaluate all 908 hold-out properties.)*

4. **Deploy & test offline on Android with AetherML**:
   ```bash
   aether check mobile_app.py
   aether serve mobile_app.py
   ```
   Scan the terminal QR code with the **AetherML** Android companion app to import and run predictions offline.
