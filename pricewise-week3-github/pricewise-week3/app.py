"""PriceWise: a Streamlit app that estimates California house prices.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

import pricewise_core as core

st.set_page_config(page_title="PriceWise", page_icon="🏠", layout="wide")


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model...")
def get_model(path: str):
    return core.load_model(path)


@st.cache_data
def get_feature_names(path: str):
    return core.load_feature_names(path)


@st.cache_data
def get_assets(path: str):
    return core.load_assets(path)


def load_resources():
    """Load model, feature list and app data. Show a clear error (no crash) if anything is wrong."""
    loaded, problems = {}, []
    sources = (("model", core.MODEL_PATH, get_model),
               ("features", core.FEATURES_PATH, get_feature_names),
               ("assets", core.ASSETS_PATH, get_assets))
    for kind, path, getter in sources:
        # Check the file on every run, so deleting it while the app is open is noticed
        # even though the loaded model is cached.
        if not path.exists():
            problems.append(core.missing_message(kind, path))
            continue
        try:
            loaded[kind] = getter(str(path))
        except Exception as exc:  # corrupted file, wrong scikit-learn version, ...
            problems.append(f"Could not load `{path.name}` ({type(exc).__name__}: {exc}). "
                            "Make sure you installed the versions from requirements.txt.")
    if problems:
        st.title("🏠 PriceWise")
        for message in problems:
            st.error(message)
        st.info("The app cannot make predictions until these files are available.")
        st.stop()
    return loaded["model"], loaded["features"], loaded["assets"]


# --------------------------------------------------------------------------- inputs
def init_state(prefix: str, assets: dict):
    defaults = core.preset_values("Typical house", assets)
    for feature, value in defaults.items():
        st.session_state.setdefault(f"{prefix}_{feature}", value)


def apply_preset(prefix: str, assets: dict):
    values = core.preset_values(st.session_state[f"{prefix}_preset"], assets)
    for feature, value in values.items():
        st.session_state[f"{prefix}_{feature}"] = value


def house_form(prefix: str, assets: dict) -> dict:
    """Draw the input widgets for one house and return the entered values."""
    init_state(prefix, assets)
    st.selectbox("Start from a preset", core.PRESET_NAMES, key=f"{prefix}_preset",
                 on_change=apply_preset, args=(prefix, assets))
    values = {}
    for feature in core.RAW_FEATURES:
        spec = core.WIDGETS[feature]
        low, high = core.limits(feature, assets["features"][feature])
        common = dict(label=core.LABELS[feature], min_value=low, max_value=high,
                      step=spec["step"], format=spec["fmt"], key=f"{prefix}_{feature}",
                      help=core.HELP[feature])
        if spec["kind"] == "slider":
            values[feature] = st.slider(**common)
        else:
            values[feature] = st.number_input(**common)
    return values


# --------------------------------------------------------------------------- results
def estimate(values: dict, model, feature_names, assets):
    """Validate the input, show messages, and return the price in dollars (or None if skipped)."""
    errors, warnings = core.validate_inputs(values, assets)
    for message in errors:
        st.error(message)
    if errors:
        st.info("Prediction skipped until the input makes sense.")
        return None
    for message in warnings:
        st.warning(message)
    try:
        return core.predict_price(model, values, feature_names)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return None


def show_chart(prices_usd, marks):
    fig = core.price_histogram(prices_usd, marks)
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- page
model, feature_names, assets = load_resources()
prices_usd = [p * core.PRICE_UNIT for p in assets["prices"]]
mae = assets.get("test_mae_usd")

st.title("🏠 PriceWise: California House Price Estimator")
st.caption("Set the characteristics of a neighbourhood and its typical house to get an instant machine-learning "
           "estimate. This is a learning project based on 1990 census data, not a real appraisal.")

with st.sidebar:
    st.header("About")
    st.write(f"**Model:** {assets.get('model_name', 'scikit-learn regressor')}")
    if mae:
        st.write(f"**Typical error:** about ±${mae:,.0f} on unseen data (mean absolute error).")
    if assets.get("test_r2") is not None:
        st.write(f"**R² on test data:** {assets['test_r2']:.2f}")
    st.write(f"**Trained on:** {assets.get('n_train', 'n/a'):,} California districts")
    st.divider()
    st.caption("Prices in the training data are capped at $500,000, so estimates for very expensive areas "
               "are too low. Do not use this app for real-world decisions.")

tab_single, tab_compare = st.tabs(["Single house", "Compare two houses"])

# ---- single house
with tab_single:
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("House features")
        values = house_form("s", assets)
    with right:
        st.subheader("Estimate")
        price = estimate(values, model, feature_names, assets)
        if price is not None:
            st.metric("Estimated price (not an appraisal)", f"${price:,.0f}")
            if mae:
                st.caption(f"Typical error of this model is about ±${mae:,.0f}, so a realistic range is "
                           f"${max(price - mae, 0):,.0f} to ${price + mae:,.0f}.")
            share = core.percentile_rank(prices_usd, price)
            st.caption(f"Higher than {share:.0f}% of the districts in the dataset.")
            if price >= 480_000:
                st.info("Prices in the training data stop at $500,000, so estimates this high are not reliable.")
            show_chart(prices_usd, [("Your estimate", price, "#e76f51")])
            with st.expander("Model input row (for debugging)"):
                st.dataframe(core.build_input_frame(values, feature_names).T.rename(columns={0: "value"}))

# ---- compare two houses
with tab_compare:
    st.write("Set up two houses and see both estimates side by side.")
    if "b_preset" not in st.session_state:
        # House B starts as a different house, so the comparison is interesting right away.
        # This must happen before the widgets are created.
        st.session_state["b_preset"] = "Luxury coastal home"
        apply_preset("b", assets)
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("House A")
        values_a = house_form("a", assets)
    with col_b:
        st.subheader("House B")
        values_b = house_form("b", assets)

    st.divider()
    res_a, res_b = st.columns(2)
    with res_a:
        price_a = estimate(values_a, model, feature_names, assets)
        if price_a is not None:
            st.metric("House A: estimated price", f"${price_a:,.0f}")
    with res_b:
        price_b = estimate(values_b, model, feature_names, assets)
        if price_b is not None:
            diff = (price_b - price_a) if price_a is not None else None
            delta = f"{'+' if diff >= 0 else '-'}${abs(diff):,.0f} vs House A" if diff is not None else None
            st.metric("House B: estimated price", f"${price_b:,.0f}", delta=delta)

    marks = []
    if price_a is not None:
        marks.append(("House A", price_a, "#2a9d8f"))
    if price_b is not None:
        marks.append(("House B", price_b, "#e76f51"))
    if marks:
        show_chart(prices_usd, marks)
