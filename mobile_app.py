"""Aether Mobile app spec for the Washington House Price Predictor ONNX pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from aether import Example, ExtractScalar, Input, OnnxModel, Output, Pipeline

ROOT = Path(__file__).resolve().parent
META_PATH = ROOT / "artifacts" / "model_metadata.json"
ONNX_META_PATH = ROOT / "artifacts" / "house_price_mobile_meta.json"
ONNX_MODEL_REL = "artifacts/house_price_mobile.onnx"

_metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
_onnx_meta = json.loads(ONNX_META_PATH.read_text(encoding="utf-8"))

CITIES: tuple[str, ...] = tuple(_metadata["cities_sorted_by_count"])
STATEZIPS: tuple[str, ...] = tuple(sorted(_metadata["zip_stats"].keys()))

ONNX_INPUT_NAMES: tuple[str, ...] = (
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
)

inputs = [
    Input(
        "city",
        kind="choice",
        label="City",
        default="Seattle",
        choices=CITIES,
    ),
    Input(
        "statezip",
        kind="choice",
        label="State & ZIP",
        default="WA 98115",
        choices=STATEZIPS,
    ),
    Input(
        "sqft_living",
        kind="integer",
        label="Living Area",
        default=1650,
        minimum=300,
        maximum=12000,
        unit="sqft",
    ),
    Input(
        "sqft_above",
        kind="integer",
        label="Above-Ground Area",
        default=1250,
        minimum=300,
        maximum=10000,
        unit="sqft",
    ),
    Input(
        "sqft_basement",
        kind="integer",
        label="Basement Area",
        default=400,
        minimum=0,
        maximum=5000,
        unit="sqft",
    ),
    Input(
        "sqft_lot",
        kind="integer",
        label="Lot Size",
        default=5200,
        minimum=500,
        maximum=500000,
        unit="sqft",
    ),
    Input(
        "bedrooms",
        kind="integer",
        label="Bedrooms",
        default=3,
        minimum=1,
        maximum=9,
    ),
    Input(
        "bathrooms",
        kind="number",
        label="Bathrooms",
        default=1.75,
        minimum=0.5,
        maximum=8.0,
    ),
    Input(
        "floors",
        kind="number",
        label="Floors",
        default=1.5,
        minimum=1.0,
        maximum=3.5,
    ),
    Input(
        "yr_built",
        kind="integer",
        label="Year Built",
        default=1948,
        minimum=1900,
        maximum=2014,
    ),
    Input(
        "yr_renovated",
        kind="integer",
        label="Year Renovated (0 if none)",
        default=0,
        minimum=0,
        maximum=2014,
    ),
    Input(
        "condition",
        kind="integer",
        label="Condition (1–5)",
        default=4,
        minimum=1,
        maximum=5,
    ),
    Input(
        "view",
        kind="integer",
        label="View Quality (0–4)",
        default=0,
        minimum=0,
        maximum=4,
    ),
    Input(
        "waterfront",
        kind="toggle",
        label="Waterfront",
        default=False,
    ),
]

examples = [
    Example(
        name=ex["name"],
        inputs={
            **ex["inputs"],
            "sqft_living": int(ex["inputs"]["sqft_living"]),
            "sqft_above": int(ex["inputs"]["sqft_above"]),
            "sqft_basement": int(ex["inputs"]["sqft_basement"]),
            "sqft_lot": int(ex["inputs"]["sqft_lot"]),
            "bedrooms": int(ex["inputs"]["bedrooms"]),
            "yr_built": int(ex["inputs"]["yr_built"]),
            "yr_renovated": int(ex["inputs"]["yr_renovated"]),
            "condition": int(ex["inputs"]["condition"]),
            "view": int(ex["inputs"]["view"]),
            "waterfront": bool(ex["inputs"]["waterfront"]),
        },
        expected={"predicted_price": float(ex["expected_price_usd"])},
        tolerance=5.0,
    )
    for ex in _onnx_meta["reference_examples"]
]

pipeline = Pipeline(
    OnnxModel(
        ONNX_MODEL_REL,
        inputs={name: name for name in ONNX_INPUT_NAMES},
        outputs={"predicted_price": "raw_price"},
    ),
    ExtractScalar("raw_price", output="predicted_price"),
    inputs=inputs,
    outputs=[
        Output(
            "predicted_price",
            view="score",
            label="Estimated Market Value",
            unit="USD",
        )
    ],
    name="Washington House Price Predictor",
    version="1.0",
    root=ROOT,
    examples=examples,
)
