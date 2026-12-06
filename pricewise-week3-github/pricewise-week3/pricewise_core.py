"""Shared logic for the PriceWise Streamlit app and the Week 3 notebook.

Keeping feature engineering, validation and prediction in one module guarantees that
the app and the notebook produce exactly the same numbers for the same input.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "price_model.joblib"
FEATURES_PATH = BASE_DIR / "feature_names.json"
ASSETS_PATH = BASE_DIR / "app_assets.json"

PRICE_UNIT = 100_000  # the model predicts in units of $100,000

# The 8 raw inputs a user can set (same names as the California Housing dataset).
RAW_FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                "Population", "AveOccup", "Latitude", "Longitude"]

LABELS = {
    "MedInc": "Median income (in $10,000s)",
    "HouseAge": "House age (years)",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "Neighbourhood population",
    "AveOccup": "Average people per household",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}

HELP = {
    "MedInc": "Median household income of the area. 5.0 means $50,000 per year.",
    "HouseAge": "Median age of the houses in the area.",
    "AveRooms": "Average number of rooms per household in the area.",
    "AveBedrms": "Average number of bedrooms per household. Cannot exceed the number of rooms.",
    "Population": "Number of people living in the block group.",
    "AveOccup": "Average number of people per household.",
    "Latitude": "North-south position (California: about 32.5 to 42.0).",
    "Longitude": "East-west position (California: about -124.4 to -114.3).",
}

# kind: widget type, step: increment, fmt: display format, is_int: whole numbers only
WIDGETS = {
    "MedInc":     {"kind": "slider", "step": 0.1,  "fmt": "%.1f", "is_int": False},
    "HouseAge":   {"kind": "slider", "step": 1,    "fmt": "%d",   "is_int": True},
    "AveRooms":   {"kind": "number", "step": 0.1,  "fmt": "%.2f", "is_int": False},
    "AveBedrms":  {"kind": "number", "step": 0.05, "fmt": "%.2f", "is_int": False},
    "Population": {"kind": "number", "step": 50,   "fmt": "%d",   "is_int": True},
    "AveOccup":   {"kind": "number", "step": 0.1,  "fmt": "%.2f", "is_int": False},
    "Latitude":   {"kind": "slider", "step": 0.01, "fmt": "%.2f", "is_int": False},
    "Longitude":  {"kind": "slider", "step": 0.01, "fmt": "%.2f", "is_int": False},
}

CITIES = {"LA": (34.05, -118.24), "SF": (37.77, -122.42), "SD": (32.72, -117.16), "SJ": (37.34, -121.89)}
CA_LAT = (32.4, 42.1)
CA_LON = (-124.6, -114.0)

PRESETS = {
    "Los Angeles area": {"MedInc": 4.5, "HouseAge": 30, "AveRooms": 5.0, "AveBedrms": 1.0,
                         "Population": 1500, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25},
    "San Francisco Bay Area": {"MedInc": 6.5, "HouseAge": 35, "AveRooms": 5.5, "AveBedrms": 1.05,
                               "Population": 1200, "AveOccup": 2.6, "Latitude": 37.77, "Longitude": -122.42},
    "Luxury coastal home": {"MedInc": 12.0, "HouseAge": 15, "AveRooms": 7.0, "AveBedrms": 1.0,
                            "Population": 900, "AveOccup": 2.5, "Latitude": 37.80, "Longitude": -122.40},
    "Inland rural town": {"MedInc": 2.5, "HouseAge": 25, "AveRooms": 5.5, "AveBedrms": 1.1,
                          "Population": 1000, "AveOccup": 3.2, "Latitude": 36.60, "Longitude": -119.50},
}
PRESET_NAMES = ["Typical house"] + list(PRESETS)

_MISSING_HINTS = {
    "model": "Run the Week 2 or Week 3 notebook to create it, then place it in the same folder as app.py.",
    "features": "It is created together with the model. Run the Week 2 or Week 3 notebook and keep it next to app.py.",
    "assets": "Run the Week 3 notebook to create it (it stores the input limits and the price histogram data).",
}
_WHAT = {"model": "Model file", "features": "Feature list", "assets": "App data file"}


# ----------------------------------------------------------------- feature engineering
def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features exactly as in the Week 2 notebook."""
    out = frame.copy()
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    dists = [np.sqrt((out["Latitude"] - lat) ** 2 + (out["Longitude"] - lon) ** 2).to_numpy()
             for lat, lon in CITIES.values()]
    out["DistToMajorCity"] = np.min(dists, axis=0)
    return out


# ----------------------------------------------------------------- loading
def missing_message(kind: str, path: Path) -> str:
    return f"{_WHAT[kind]} not found: `{Path(path).name}`. {_MISSING_HINTS[kind]}"


def _require(kind: str, path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(missing_message(kind, path))
    return path


def load_model(path=MODEL_PATH):
    return joblib.load(_require("model", path))


def load_feature_names(path=FEATURES_PATH) -> list:
    with open(_require("features", path)) as f:
        return json.load(f)


def load_assets(path=ASSETS_PATH) -> dict:
    with open(_require("assets", path)) as f:
        return json.load(f)


# ----------------------------------------------------------------- input handling
def limits(feature: str, rng: dict):
    """Slider limits taken from the training data (min and max)."""
    if WIDGETS[feature]["is_int"]:
        return int(math.floor(rng["min"])), int(math.ceil(rng["max"]))
    return float(math.floor(rng["min"] * 100) / 100), float(math.ceil(rng["max"] * 100) / 100)


def _cast(feature: str, value, assets: dict):
    lo, hi = limits(feature, assets["features"][feature])
    value = min(max(float(value), lo), hi)
    return int(round(value)) if WIDGETS[feature]["is_int"] else round(value, 2)


def preset_values(name: str, assets: dict) -> dict:
    if name == "Typical house":
        raw = {f: assets["features"][f]["median"] for f in RAW_FEATURES}
    else:
        raw = PRESETS[name]
    return {f: _cast(f, raw[f], assets) for f in RAW_FEATURES}


def validate_inputs(values: dict, assets: dict):
    """Return (errors, warnings). Errors block the prediction, warnings do not."""
    errors, warnings = [], []

    for f in RAW_FEATURES:
        v = values.get(f)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not math.isfinite(v):
            errors.append(f"{LABELS[f]} is missing or not a valid number.")
    if errors:
        return errors, warnings

    rooms, beds = values["AveRooms"], values["AveBedrms"]
    if rooms <= 0 or beds <= 0:
        errors.append("Rooms and bedrooms must be greater than zero.")
    elif beds > rooms:
        errors.append(f"Average bedrooms ({beds:g}) cannot be greater than average rooms ({rooms:g}). "
                      "Please fix the inputs.")
    if not (CA_LAT[0] <= values["Latitude"] <= CA_LAT[1] and CA_LON[0] <= values["Longitude"] <= CA_LON[1]):
        errors.append("These coordinates are outside California. The model was trained on California data only.")
    if errors:
        return errors, warnings

    tol = 0.011
    for f in RAW_FEATURES:
        r, v = assets["features"][f], values[f]
        if v < r["min"] - tol or v > r["max"] + tol:
            warnings.append(f"{LABELS[f]} = {v:g} is outside the range of the training data "
                            f"({r['min']:g} to {r['max']:g}). The estimate is unreliable.")
        elif v < r["p01"] or v > r["p99"]:
            warnings.append(f"{LABELS[f]} = {v:g} is unusual (most areas are between {r['p01']:g} and "
                            f"{r['p99']:g}). The estimate may be less reliable.")
    if beds / rooms > 0.5:
        warnings.append("More than half of all rooms are bedrooms, which is very rare in the data.")
    return errors, warnings


def build_input_frame(values: dict, feature_names) -> pd.DataFrame:
    """One-row DataFrame with the exact column names and order used in training."""
    missing = [f for f in RAW_FEATURES if f not in values or values[f] is None]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    raw = pd.DataFrame([{f: float(values[f]) for f in RAW_FEATURES}])
    full = add_features(raw)
    absent = [f for f in feature_names if f not in full.columns]
    if absent:
        raise ValueError(f"The model expects features this app cannot build: {absent}")
    return full[list(feature_names)]


def predict_price(model, values: dict, feature_names) -> float:
    """Predicted price in dollars."""
    frame = build_input_frame(values, feature_names)
    expected = list(getattr(model, "feature_names_in_", feature_names))
    if list(frame.columns) != expected:
        raise ValueError(f"Column mismatch. App sends {list(frame.columns)} but the model expects {expected}.")
    return float(max(model.predict(frame)[0], 0.0) * PRICE_UNIT)


# ----------------------------------------------------------------- display helpers
def percentile_rank(prices_usd, price: float) -> float:
    return float((np.asarray(prices_usd) < price).mean() * 100)


def price_histogram(prices_usd, marks, title="Where does this estimate fall among California house prices?"):
    """Histogram of all prices with one vertical line per (label, price, colour) in `marks`."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.hist(prices_usd, bins=50, color="#cbd5e1", edgecolor="white")
    for label, value, color in marks:
        ax.axvline(value, color=color, lw=2.5, label=f"{label}: ${value:,.0f}")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x / 1000:,.0f}K"))
    ax.set_xlabel("Median house value of the district")
    ax.set_ylabel("Number of districts")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    if marks:
        ax.legend()
    fig.tight_layout()
    return fig
