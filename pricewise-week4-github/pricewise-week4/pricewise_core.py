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


# =====================================================================================
# Week 4: what-if explorer, feature drivers and map helpers
# =====================================================================================
SHORT = {
    "MedInc": "median income", "HouseAge": "house age", "AveRooms": "average rooms",
    "AveBedrms": "average bedrooms", "Population": "neighbourhood population",
    "AveOccup": "people per household", "Latitude": "latitude", "Longitude": "longitude",
    "BedroomRatio": "bedroom-to-room ratio", "RoomsPerPerson": "rooms per person",
    "DistToMajorCity": "distance to a major city",
}

PLAIN = {
    "MedInc": "the typical income of the people living nearby. Richer areas have more expensive houses.",
    "Latitude": "how far north or south the area is. In California this separates the expensive Bay Area and "
                "the cheaper far north and Central Valley.",
    "Longitude": "how far east (inland) or west (coast) the area is. Coastal areas cost more than inland ones.",
    "DistToMajorCity": "how close the area is to Los Angeles, San Francisco, San Diego or San Jose.",
    "AveOccup": "how many people share each household. Crowded households often mean less expensive areas.",
    "HouseAge": "how old the houses are.",
    "AveRooms": "how many rooms the typical home has.",
    "AveBedrms": "how many bedrooms the typical home has.",
    "Population": "how many people live in the neighbourhood.",
    "BedroomRatio": "what share of the rooms are bedrooms.",
    "RoomsPerPerson": "how much room each person has.",
}

LOCATION_FEATURES = ["Latitude", "Longitude", "DistToMajorCity"]


def _fmt(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.2f}"


def _usd_axis(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter
    formatter = FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


# ----------------------------------------------------------------- what-if
def what_if_curve(model, values: dict, feature_names, feature: str, assets: dict,
                  n: int = 30, full_range: bool = True) -> pd.DataFrame:
    """Predicted price for `n` values of one feature, all other inputs kept as they are.

    All `n` rows are built as ONE DataFrame and predicted with ONE call to model.predict.
    full_range=True uses the training minimum and maximum (as in the task);
    full_range=False uses the 1st to 99th percentile (cleaner for charts and rankings).
    Rows with bedrooms > rooms are impossible and get NaN instead of a price.
    """
    rng = assets["features"][feature]
    low, high = limits(feature, rng) if full_range else (rng["p01"], rng["p99"])
    grid = np.linspace(low, high, n)

    raw = pd.DataFrame([{f: float(values[f]) for f in RAW_FEATURES}] * n)
    raw[feature] = grid
    frame = add_features(raw)[list(feature_names)]

    expected = list(getattr(model, "feature_names_in_", feature_names))
    if list(frame.columns) != expected:
        raise ValueError(f"Column mismatch. App sends {list(frame.columns)} but the model expects {expected}.")

    prices = np.maximum(model.predict(frame), 0.0) * PRICE_UNIT
    possible = (raw["AveBedrms"] <= raw["AveRooms"]).to_numpy()
    return pd.DataFrame({feature: grid, "price": np.where(possible, prices, np.nan)})


def describe_what_if(curve: pd.DataFrame, feature: str) -> str:
    """Plain-language summary of a what-if curve."""
    c = curve.dropna()
    if len(c) < 2:
        return "There is not enough valid data to describe this line."
    low = c.loc[c["price"].idxmin()]
    high = c.loc[c["price"].idxmax()]
    diffs = np.diff(c["price"].to_numpy())
    up, down = float((diffs > 0).mean()), float((diffs < 0).mean())
    trend = "mostly rises" if up >= 0.6 else "mostly falls" if down >= 0.6 else "goes up and down"
    return (f"As **{SHORT[feature]}** goes from {_fmt(c[feature].iloc[0])} to {_fmt(c[feature].iloc[-1])}, "
            f"the estimate **{trend}**. The lowest estimate is **${low['price']:,.0f}** (at {_fmt(low[feature])}) "
            f"and the highest is **${high['price']:,.0f}** (at {_fmt(high[feature])}), "
            f"a swing of **${high['price'] - low['price']:,.0f}**.")


def what_if_chart(curve: pd.DataFrame, feature: str, current_value: float, current_price: float):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(curve[feature], curve["price"], "o-", color="#2a9d8f", lw=2, ms=4, label="Predicted price")
    ax.axvline(current_value, color="#e76f51", ls="--", lw=1.5)
    ax.scatter([current_value], [current_price], color="#e76f51", s=80, zorder=5,
               label=f"Your house: ${current_price:,.0f}")
    ax.set_xlabel(LABELS[feature])
    ax.set_ylabel("Estimated price")
    _usd_axis(ax)
    ax.set_title(f"What if {SHORT[feature]} changes? (all other inputs stay the same)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def feature_swings(model, values: dict, feature_names, assets: dict, n: int = 30) -> pd.Series:
    """How much each input can move the estimate (highest minus lowest price over its typical range)."""
    out = {}
    for f in RAW_FEATURES:
        prices = what_if_curve(model, values, feature_names, f, assets, n=n, full_range=False)["price"].dropna()
        out[f] = float(prices.max() - prices.min()) if len(prices) else 0.0
    return pd.Series(out).sort_values(ascending=False)


def swing_summary(swings: pd.Series, n: int = 2) -> str:
    top = list(swings.head(n).items())
    parts = [f"**{SHORT[f]}** (about ${v:,.0f})" for f, v in top]
    return ("For **your current house**, the inputs that move the estimate the most are " + " and ".join(parts) +
            ". Each bar below is the difference between the highest and lowest estimate when that one input "
            "sweeps across its typical range (1st to 99th percentile) while everything else stays fixed.")


# ----------------------------------------------------------------- feature importance
def importance_summary(importance: dict, n: int = 3) -> str:
    """Plain-language explanation of permutation importance (values = increase in $ error)."""
    positive = {k: max(float(v), 0.0) for k, v in importance.items()}
    total = sum(positive.values()) or 1.0
    ranked = sorted(positive.items(), key=lambda kv: kv[1], reverse=True)
    lines = ["The features the model relies on most (measured by how much the error grows when a feature is "
             "shuffled on data the model has not seen):", ""]
    for i, (f, v) in enumerate(ranked[:n], start=1):
        lines.append(f"{i}. **{SHORT[f].capitalize()}** ({v / total:.0%} of the total): {PLAIN.get(f, '')}")
    if all(f in positive for f in LOCATION_FEATURES):
        share = sum(positive[f] for f in LOCATION_FEATURES) / total
        lines += ["", f"Taken together, **location** (latitude, longitude and distance to big cities) accounts for "
                      f"about **{share:.0%}** of the model's total importance. Because these three features carry "
                      "similar information, they share the credit with each other."]
    return "\n".join(lines)


def barh_chart(series: pd.Series, title: str, xlabel: str, money: bool = False, color: str = "#4c72b0"):
    import matplotlib.pyplot as plt

    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1.4))
    ax.barh([SHORT.get(k, k) for k in s.index], s.values, color=color)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    if money:
        _usd_axis(ax, "x")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- map
PRICE_BINS = [  # (upper limit in $, hex colour, emoji, label)
    (150_000, "#4c78a8", "🔵", "under $150K"),
    (300_000, "#54a24b", "🟢", "$150K to $300K"),
    (450_000, "#f58518", "🟠", "$300K to $450K"),
    (float("inf"), "#d62728", "🔴", "over $450K"),
]
YOU_COLOR = "#7b2cbf"


def price_color(price_usd: float) -> str:
    for limit, color, _, _ in PRICE_BINS:
        if price_usd < limit:
            return color
    return PRICE_BINS[-1][1]


def map_legend() -> str:
    return "  ".join(f"{emoji} {label}" for _, _, emoji, label in PRICE_BINS) + "  🟣 your house"


def map_frame(sample: dict, values: dict | None = None) -> pd.DataFrame:
    """DataFrame for st.map: houses coloured by price, plus one large marker for the user's house."""
    df = pd.DataFrame({"latitude": sample["latitude"], "longitude": sample["longitude"]})
    df["color"] = [price_color(p) for p in sample["price"]]
    df["size"] = 900
    if values is not None:
        you = pd.DataFrame({"latitude": [float(values["Latitude"])], "longitude": [float(values["Longitude"])],
                            "color": [YOU_COLOR], "size": [9000]})
        df = pd.concat([df, you], ignore_index=True)
    return df
