"""Train and export a self-contained, mobile-ready ONNX house price pipeline.

Reads the cleaned dataset (`artifacts/cleaned_market_data.csv`), compares pure
scikit-learn ONNX-exportable pipelines trained on `log1p(price)`, converts the
winning pipeline via `skl2onnx` with an appended `Exp -> Sub(1)` inverse transform
so the ONNX graph outputs predictions directly in US dollars, and verifies
numerical parity against `onnxruntime`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

from src.features import compute_regression_metrics

RANDOM_STATE = 42

NUMERIC_COLS: list[str] = [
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
]

CATEGORICAL_COLS: list[str] = ["city", "statezip"]
ALL_FEATURE_COLS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS

ARTIFACTS_DIR = Path("artifacts")
MARKET_CSV = ARTIFACTS_DIR / "cleaned_market_data.csv"
ONNX_OUT_PATH = ARTIFACTS_DIR / "house_price_mobile.onnx"
META_OUT_PATH = ARTIFACTS_DIR / "house_price_mobile_meta.json"


def build_onnx_preprocessor() -> ColumnTransformer:
    """Create a 100% skl2onnx-compatible ColumnTransformer."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_enc, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Cast numeric features to float32 and categoricals to clean strings."""
    out = df[ALL_FEATURE_COLS].copy()
    for col in NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    for col in CATEGORICAL_COLS:
        out[col] = out[col].fillna("").astype(str).str.strip()
    return out


def to_ort_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a DataFrame into the dictionary of tensors expected by ONNX Runtime."""
    inputs: dict[str, np.ndarray] = {}
    for col in NUMERIC_COLS:
        inputs[col] = df[[col]].to_numpy(dtype=np.float32)
    for col in CATEGORICAL_COLS:
        inputs[col] = df[[col]].to_numpy(dtype=object)
    return inputs


def append_expm1_output(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Append Exp -> Sub(1.0) nodes so the ONNX graph directly outputs dollar prices."""
    graph = onnx_model.graph
    old_output = graph.output[0]
    orig_out_name = old_output.name

    const_one = numpy_helper.from_array(
        np.array([1.0], dtype=np.float32),
        name="const_one_expm1",
    )
    graph.initializer.append(const_one)

    exp_node = helper.make_node(
        "Exp",
        inputs=[orig_out_name],
        outputs=["exp_log_price"],
        name="TargetExp",
    )
    sub_node = helper.make_node(
        "Sub",
        inputs=["exp_log_price", "const_one_expm1"],
        outputs=["predicted_price"],
        name="TargetExpm1",
    )
    graph.node.extend([exp_node, sub_node])

    dims = [
        d.dim_value if d.dim_value > 0 else None
        for d in old_output.type.tensor_type.shape.dim
    ]
    if not dims:
        dims = [None, 1]

    graph.output.remove(old_output)
    graph.output.append(
        helper.make_tensor_value_info("predicted_price", TensorProto.FLOAT, dims)
    )
    onnx_model.ir_version = min(onnx_model.ir_version, 9)
    return onnx_model


def main() -> None:
    if not MARKET_CSV.exists():
        raise FileNotFoundError(
            f"Missing {MARKET_CSV}. Run `house_price_prediction.ipynb` first."
        )

    raw_df = pd.read_csv(MARKET_CSV)
    X_all = prepare_frame(raw_df)
    y_all = raw_df["price"].astype(np.float64)
    strata = pd.qcut(y_all, q=10, labels=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=strata,
    )
    y_train_log = np.log1p(y_train.to_numpy())

    candidates = {
        "GradientBoostingRegressor": Pipeline(
            steps=[
                ("prep", build_onnx_preprocessor()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=350,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.85,
                        min_samples_leaf=8,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Stacking (GBR + Ridge)": Pipeline(
            steps=[
                ("prep", build_onnx_preprocessor()),
                (
                    "model",
                    StackingRegressor(
                        estimators=[
                            (
                                "gbr",
                                GradientBoostingRegressor(
                                    n_estimators=350,
                                    learning_rate=0.05,
                                    max_depth=4,
                                    subsample=0.85,
                                    min_samples_leaf=8,
                                    random_state=RANDOM_STATE,
                                ),
                            ),
                            ("ridge", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
                        ],
                        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 25)),
                        cv=5,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }

    best_name = None
    best_pipe = None
    best_metrics = None
    best_sk_preds = None

    print(f"Training mobile ONNX candidates on {len(X_train):,} train / {len(X_test):,} test rows...")
    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train_log)
        fit_s = time.perf_counter() - t0
        sk_preds = np.maximum(np.expm1(pipe.predict(X_test)), 1.0)
        metrics = compute_regression_metrics(y_test, sk_preds)
        print(
            f"  {name:26s} | R2={metrics['R2']:.4f} | RMSE=${metrics['RMSE']:,.0f} | "
            f"MAE=${metrics['MAE']:,.0f} | MAPE={metrics['MAPE']:.2f}% | Fit={fit_s:.2f}s"
        )
        if best_metrics is None or metrics["RMSE"] < best_metrics["RMSE"]:
            best_name = name
            best_pipe = pipe
            best_metrics = metrics
            best_sk_preds = sk_preds

    assert best_pipe is not None and best_metrics is not None and best_sk_preds is not None
    print(f"\nSelected mobile ONNX model: {best_name}")

    initial_types = [
        (col, FloatTensorType([None, 1])) for col in NUMERIC_COLS
    ] + [
        (col, StringTensorType([None, 1])) for col in CATEGORICAL_COLS
    ]

    onnx_model = convert_sklearn(
        best_pipe,
        name="WashingtonHousePricePipeline",
        initial_types=initial_types,
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    onnx_model = append_expm1_output(onnx_model)
    onnx.checker.check_model(onnx_model)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save_model(onnx_model, str(ONNX_OUT_PATH))
    size_kb = ONNX_OUT_PATH.stat().st_size / 1024.0
    print(f"Saved ONNX graph to {ONNX_OUT_PATH} ({size_kb:.1f} KB)")

    # Verify ONNX Runtime parity on all 908 test rows
    session = ort.InferenceSession(
        str(ONNX_OUT_PATH), providers=["CPUExecutionProvider"]
    )
    ort_preds = session.run(None, to_ort_inputs(X_test))[0].reshape(-1)

    abs_diff = np.abs(best_sk_preds - ort_preds)
    rel_diff_pct = abs_diff / np.maximum(best_sk_preds, 1.0) * 100.0
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    median_rel_diff_pct = float(np.median(rel_diff_pct))
    mean_rel_diff_pct = float(np.mean(rel_diff_pct))
    max_rel_diff_pct = float(np.max(rel_diff_pct))

    print(
        f"ONNX Runtime parity (908 rows): median_rel_diff={median_rel_diff_pct:.5f}%, "
        f"mean_rel_diff={mean_rel_diff_pct:.5f}% (mean_abs=${mean_abs_diff:.2f}), "
        f"max_rel_diff={max_rel_diff_pct:.5f}% (max_abs=${max_abs_diff:.2f})"
    )
    assert median_rel_diff_pct < 0.001, (
        f"ONNX median relative error too high: {median_rel_diff_pct:.5f}%"
    )
    assert mean_rel_diff_pct < 0.02, (
        f"ONNX mean relative error too high: {mean_rel_diff_pct:.5f}%"
    )
    assert max_rel_diff_pct < 1.0, (
        f"ONNX max relative error too high: {max_rel_diff_pct:.5f}%"
    )

    # Benchmark single-row latency
    single_ort = to_ort_inputs(X_test.iloc[[0]])
    t_start = time.perf_counter()
    for _ in range(100):
        _ = session.run(None, single_ort)
    avg_latency_ms = (time.perf_counter() - t_start) / 100.0 * 1000.0
    print(f"Single-row ONNX Runtime latency: {avg_latency_ms:.3f} ms")

    # Verified reference examples for mobile testing
    ref_samples = [
        {
            "name": "Seattle Classic",
            "inputs": {
                "bedrooms": 3.0,
                "bathrooms": 1.75,
                "sqft_living": 1650.0,
                "sqft_lot": 5200.0,
                "floors": 1.5,
                "waterfront": 0.0,
                "view": 0.0,
                "condition": 4.0,
                "sqft_above": 1250.0,
                "sqft_basement": 400.0,
                "yr_built": 1948.0,
                "yr_renovated": 0.0,
                "city": "Seattle",
                "statezip": "WA 98115",
            },
        },
        {
            "name": "Bellevue Executive",
            "inputs": {
                "bedrooms": 4.0,
                "bathrooms": 2.75,
                "sqft_living": 3100.0,
                "sqft_lot": 9800.0,
                "floors": 2.0,
                "waterfront": 0.0,
                "view": 1.0,
                "condition": 4.0,
                "sqft_above": 3100.0,
                "sqft_basement": 0.0,
                "yr_built": 1998.0,
                "yr_renovated": 0.0,
                "city": "Bellevue",
                "statezip": "WA 98006",
            },
        },
        {
            "name": "Kent Suburban",
            "inputs": {
                "bedrooms": 3.0,
                "bathrooms": 2.0,
                "sqft_living": 1850.0,
                "sqft_lot": 7600.0,
                "floors": 2.0,
                "waterfront": 0.0,
                "view": 0.0,
                "condition": 3.0,
                "sqft_above": 1850.0,
                "sqft_basement": 0.0,
                "yr_built": 1989.0,
                "yr_renovated": 0.0,
                "city": "Kent",
                "statezip": "WA 98042",
            },
        },
    ]

    for sample in ref_samples:
        sdf = prepare_frame(pd.DataFrame([sample["inputs"]]))
        pred_dollar = float(session.run(None, to_ort_inputs(sdf))[0].reshape(-1)[0])
        sample["expected_price_usd"] = round(pred_dollar, 2)
        print(f"  Reference '{sample['name']}': ${pred_dollar:,.2f}")

    meta = {
        "model_name": best_name,
        "onnx_path": str(ONNX_OUT_PATH),
        "onnx_size_kb": round(size_kb, 2),
        "ir_version": int(onnx_model.ir_version),
        "opsets": {imp.domain or "ai.onnx": int(imp.version) for imp in onnx_model.opset_import},
        "inputs": [
            {"name": inp.name, "type": inp.type, "shape": inp.shape}
            for inp in session.get_inputs()
        ],
        "outputs": [
            {"name": out.name, "type": out.type, "shape": out.shape}
            for out in session.get_outputs()
        ],
        "test_metrics": best_metrics,
        "parity": {
            "max_abs_diff_usd": max_abs_diff,
            "mean_abs_diff_usd": mean_abs_diff,
            "median_rel_diff_pct": median_rel_diff_pct,
            "mean_rel_diff_pct": mean_rel_diff_pct,
            "max_rel_diff_pct": max_rel_diff_pct,
        },
        "single_row_latency_ms": round(avg_latency_ms, 3),
        "reference_examples": ref_samples,
    }
    META_OUT_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved ONNX metadata to {META_OUT_PATH}")


if __name__ == "__main__":
    main()
