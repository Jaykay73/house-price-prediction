"""Shared data cleaning, feature engineering, preprocessing, and SHAP utilities.

This module is imported by both the training notebook (`house_price_prediction.ipynb`)
and the Streamlit inference application (`app.py`) to guarantee zero train/serve skew
and clean `joblib` serialization.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

REFERENCE_YEAR: int = 2014

RAW_FEATURE_COLUMNS: list[str] = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "city",
    "statezip",
]

NUMERIC_ENGINEERED_FEATURES: list[str] = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "effective_yr_renovated",
    "is_renovated",
    "house_age",
    "effective_age",
    "has_basement",
    "basement_ratio",
    "living_to_lot_ratio",
    "log_sqft_living",
    "log_sqft_lot",
    "log_sqft_above",
    "log_sqft_basement",
    "sqft_per_bedroom",
    "total_rooms",
    "sqft_per_room",
    "bath_per_bed",
    "sqft_per_floor",
    "luxury_score",
]

CATEGORICAL_ENGINEERED_FEATURES: list[str] = [
    "city",
    "statezip",
    "zip_prefix",
]

SHAP_DRIVER_GROUPS: dict[str, set[str]] = {
    "Living Area & Layout": {
        "sqft_living",
        "log_sqft_living",
        "sqft_above",
        "log_sqft_above",
        "sqft_per_floor",
        "floors",
    },
    "Location (City & ZIP)": {
        "city",
        "statezip",
        "zip_prefix",
    },
    "Waterfront & View": {
        "waterfront",
        "view",
        "luxury_score",
    },
    "Bedrooms & Bathrooms": {
        "bedrooms",
        "bathrooms",
        "total_rooms",
        "sqft_per_bedroom",
        "sqft_per_room",
        "bath_per_bed",
    },
    "Lot Size & Density": {
        "sqft_lot",
        "log_sqft_lot",
        "living_to_lot_ratio",
    },
    "Age & Renovation": {
        "yr_built",
        "effective_yr_renovated",
        "is_renovated",
        "house_age",
        "effective_age",
    },
    "Condition": {
        "condition",
    },
    "Basement": {
        "sqft_basement",
        "log_sqft_basement",
        "has_basement",
        "basement_ratio",
    },
}


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply principled, domain-justified cleaning rules to the raw housing data.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned copy of the dataset with reset integer index.
    audit_counts : dict[str, int]
        Row counts at each stage of cleaning for full auditability.
    """
    audit: dict[str, int] = {"raw_rows": int(len(df))}

    work = df.copy()
    before_dedup = len(work)
    work = work.drop_duplicates()
    audit["exact_duplicates_removed"] = int(before_dedup - len(work))

    before_zero_price = len(work)
    work = work[work["price"] > 0].copy()
    audit["zero_or_negative_price_removed"] = int(before_zero_price - len(work))

    before_size = len(work)
    work = work[
        (work["sqft_living"] > 0)
        & (work["sqft_lot"] > 0)
        & (work["bedrooms"] > 0)
        & (work["bathrooms"] > 0)
    ].copy()
    audit["zero_rooms_or_invalid_sqft_removed"] = int(before_size - len(work))

    ppsf = work["price"] / work["sqft_living"]
    before_outliers = len(work)
    valid_price_mask = (
        (work["price"] >= 50_000)
        & (work["price"] <= 8_000_000)
        & (ppsf >= 65.0)
        & (ppsf <= 900.0)
    )
    work = work[valid_price_mask].copy()
    audit["price_and_ppsf_anomalies_removed"] = int(before_outliers - len(work))
    audit["cleaned_rows"] = int(len(work))
    audit["total_removed"] = int(audit["raw_rows"] - audit["cleaned_rows"])

    return work.reset_index(drop=True), audit


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain feature transformer for housing records.

    Accepts a DataFrame containing at least `RAW_FEATURE_COLUMNS` and produces
    engineered numeric and categorical columns with zero target leakage.
    """

    def __init__(self, reference_year: int = REFERENCE_YEAR) -> None:
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y: Iterable | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        else:
            X_df = X[RAW_FEATURE_COLUMNS].copy()

        yr_built = pd.to_numeric(X_df["yr_built"], errors="coerce").fillna(1975).astype(float)
        yr_renovated_raw = (
            pd.to_numeric(X_df["yr_renovated"], errors="coerce").fillna(0).astype(float)
        )
        # Sanitize anomalous records where 0 < yr_renovated <= yr_built
        effective_yr_renovated = np.where(yr_renovated_raw > yr_built, yr_renovated_raw, 0.0)
        is_renovated = (yr_renovated_raw > yr_built).astype(int)

        house_age = np.clip(self.reference_year - yr_built, 0.0, None)
        last_major_year = np.where(yr_renovated_raw > yr_built, yr_renovated_raw, yr_built)
        effective_age = np.clip(self.reference_year - last_major_year, 0.0, None)

        bedrooms = pd.to_numeric(X_df["bedrooms"], errors="coerce").fillna(3.0).astype(float)
        bathrooms = pd.to_numeric(X_df["bathrooms"], errors="coerce").fillna(2.0).astype(float)
        sqft_living = np.maximum(
            pd.to_numeric(X_df["sqft_living"], errors="coerce").fillna(1800.0).astype(float),
            1.0,
        )
        sqft_lot = np.maximum(
            pd.to_numeric(X_df["sqft_lot"], errors="coerce").fillna(7500.0).astype(float),
            1.0,
        )
        floors = np.maximum(
            pd.to_numeric(X_df["floors"], errors="coerce").fillna(1.0).astype(float),
            1.0,
        )
        waterfront = pd.to_numeric(X_df["waterfront"], errors="coerce").fillna(0.0).astype(float)
        view = pd.to_numeric(X_df["view"], errors="coerce").fillna(0.0).astype(float)
        condition = pd.to_numeric(X_df["condition"], errors="coerce").fillna(3.0).astype(float)
        sqft_above = np.maximum(
            pd.to_numeric(X_df["sqft_above"], errors="coerce").fillna(sqft_living).astype(float),
            0.0,
        )
        sqft_basement = np.maximum(
            pd.to_numeric(X_df["sqft_basement"], errors="coerce").fillna(0.0).astype(float),
            0.0,
        )

        city = X_df["city"].fillna("Seattle").astype(str).str.strip()
        statezip = X_df["statezip"].fillna("WA 98103").astype(str).str.strip()
        zip_prefix = statezip.str.slice(0, 6)

        total_rooms = bedrooms + bathrooms

        out = pd.DataFrame(
            {
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "waterfront": waterfront,
                "view": view,
                "condition": condition,
                "sqft_above": sqft_above,
                "sqft_basement": sqft_basement,
                "yr_built": yr_built,
                "effective_yr_renovated": effective_yr_renovated,
                "is_renovated": is_renovated,
                "house_age": house_age,
                "effective_age": effective_age,
                "has_basement": (sqft_basement > 0).astype(int),
                "basement_ratio": sqft_basement / np.maximum(sqft_living, 1.0),
                "living_to_lot_ratio": sqft_living / np.maximum(sqft_lot, 1.0),
                "log_sqft_living": np.log1p(sqft_living),
                "log_sqft_lot": np.log1p(sqft_lot),
                "log_sqft_above": np.log1p(sqft_above),
                "log_sqft_basement": np.log1p(sqft_basement),
                "sqft_per_bedroom": sqft_living / np.maximum(bedrooms, 0.5),
                "total_rooms": total_rooms,
                "sqft_per_room": sqft_living / np.maximum(total_rooms, 1.0),
                "bath_per_bed": bathrooms / np.maximum(bedrooms, 0.5),
                "sqft_per_floor": sqft_living / np.maximum(floors, 1.0),
                "luxury_score": waterfront * 3.0 + view * 1.5 + (condition - 3.0) * 0.5,
                "city": city,
                "statezip": statezip,
                "zip_prefix": zip_prefix,
            },
            index=X_df.index,
        )
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(
            NUMERIC_ENGINEERED_FEATURES + CATEGORICAL_ENGINEERED_FEATURES,
            dtype=object,
        )


def build_preprocessor(random_state: int = 42) -> ColumnTransformer:
    """Create the leakage-free ColumnTransformer for numeric & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    target_enc = TargetEncoder(
        smooth="auto",
        target_type="continuous",
        cv=5,
        random_state=random_state,
    )

    ohe = OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=25,
        sparse_output=False,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_ENGINEERED_FEATURES),
            ("cat_te", target_enc, ["city", "statezip", "zip_prefix"]),
            ("cat_ohe", ohe, ["city", "zip_prefix"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def compute_regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Compute comprehensive original-dollar regression accuracy metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 1.0)
    pct_err = np.abs(yt - yp) / np.maximum(yt, 1.0)

    return {
        "R2": float(r2_score(yt, yp)),
        "RMSE": float(root_mean_squared_error(yt, yp)),
        "MAE": float(mean_absolute_error(yt, yp)),
        "MedAE": float(median_absolute_error(yt, yp)),
        "MAPE": float(mean_absolute_percentage_error(yt, yp) * 100.0),
        "Within_10pct": float(np.mean(pct_err <= 0.10) * 100.0),
        "Within_20pct": float(np.mean(pct_err <= 0.20) * 100.0),
    }


def _map_transformed_feature_to_group(feat_name: str) -> str:
    """Map a ColumnTransformer output feature name to its domain driver group."""
    if feat_name.startswith("cat_te__") or feat_name.startswith("cat_ohe__"):
        return "Location (City & ZIP)"

    raw_name = feat_name.split("__", 1)[-1]
    for group_name, cols in SHAP_DRIVER_GROUPS.items():
        if raw_name in cols:
            return group_name
    return "Other"


def group_shap_contributions(
    feature_names: Iterable[str],
    shap_values: Iterable[float],
    base_price: float | None = None,
    predicted_price: float | None = None,
) -> pd.DataFrame:
    """Aggregate transformed-feature log-space SHAP values into domain driver groups.

    When `base_price` and `predicted_price` are supplied, log-space SHAP contributions
    are converted into exact additive dollar contributions that sum to
    `predicted_price - base_price`.
    """
    names = list(feature_names)
    vals = np.asarray(list(shap_values), dtype=float)

    grouped_log: dict[str, float] = {group: 0.0 for group in SHAP_DRIVER_GROUPS}
    for fname, sval in zip(names, vals):
        group = _map_transformed_feature_to_group(str(fname))
        grouped_log[group] = grouped_log.get(group, 0.0) + float(sval)

    rows = [
        {"Driver": group, "Log_SHAP": log_val}
        for group, log_val in grouped_log.items()
    ]
    df_out = pd.DataFrame(rows)

    if base_price is not None and predicted_price is not None:
        total_delta_dollar = float(predicted_price) - float(base_price)
        total_log_delta = float(df_out["Log_SHAP"].sum())
        if abs(total_log_delta) > 1e-9:
            df_out["Dollar_Impact"] = (
                df_out["Log_SHAP"] / total_log_delta
            ) * total_delta_dollar
        else:
            df_out["Dollar_Impact"] = 0.0
    else:
        df_out["Dollar_Impact"] = 0.0

    df_out["Abs_Log_SHAP"] = df_out["Log_SHAP"].abs()
    df_out = df_out.sort_values("Abs_Log_SHAP", ascending=False).reset_index(drop=True)
    return df_out
