"""PriceWise: a Streamlit app that estimates California house prices and explains them.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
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


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_map(sample: dict, values: dict):
    data = core.map_frame(sample, values)
    try:
        st.map(data, latitude="latitude", longitude="longitude", color="color", size="size")
    except TypeError:  # older Streamlit versions do not support colour and size
        st.map(data[["latitude", "longitude"]])


# --------------------------------------------------------------------------- page
model, feature_names, assets = load_resources()
prices_usd = [p * core.PRICE_UNIT for p in assets["prices"]]
mae = assets.get("test_mae_usd")

st.title("🏠 PriceWise: California House Price Estimator")
st.info("📅 **Estimates are based on 1990 California census data** (median values for neighbourhoods, not single "
        "houses). This is a learning project, not a real appraisal.")

# ---- sidebar: all inputs for the main house
with st.sidebar:
    st.header("🏡 House features")
    values = house_form("s", assets)
    st.divider()
    with st.expander("About this model"):
        st.write(f"**Model:** {assets.get('model_name', 'scikit-learn regressor')}")
        if mae:
            st.write(f"**Typical error:** about ±${mae:,.0f} on unseen data.")
        if assets.get("test_r2") is not None:
            st.write(f"**R² on test data:** {assets['test_r2']:.2f}")
        st.write(f"**Trained on:** {assets.get('n_train', 0):,} California districts")
        st.caption("Prices in the training data are capped at $500,000, so estimates for very expensive areas "
                   "are too low.")

# ---- validation banner (visible on every tab)
errors, warnings = core.validate_inputs(values, assets)
price = None
if errors:
    for message in errors:
        st.error(message)
    st.info("Prediction skipped until the input in the sidebar makes sense.")
else:
    try:
        price = core.predict_price(model, values, feature_names)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

tab_est, tab_whatif, tab_map, tab_drivers, tab_compare = st.tabs(
    ["💰 Estimate", "🔀 What-if explorer", "🗺️ Map", "🔍 What drives price?", "⚖️ Compare two houses"])

# ---- 1. estimate
with tab_est:
    if price is not None:
        for message in warnings:
            st.warning(message)
        st.metric("Estimated price (not an appraisal)", f"${price:,.0f}")
        if mae:
            st.caption(f"Typical error of this model is about ±${mae:,.0f}, so a realistic range is "
                       f"${max(price - mae, 0):,.0f} to ${price + mae:,.0f}.")
        st.caption(f"Higher than {core.percentile_rank(prices_usd, price):.0f}% of the districts in the dataset.")
        if price >= 480_000:
            st.info("Prices in the training data stop at $500,000, so estimates this high are not reliable.")
        show_figure(core.price_histogram(prices_usd, [("Your estimate", price, "#e76f51")]))
        with st.expander("Model input row (for debugging)"):
            st.dataframe(core.build_input_frame(values, feature_names).T.rename(columns={0: "value"}))
    else:
        st.write("Fix the inputs in the sidebar to see an estimate.")

# ---- 2. what-if explorer
with tab_whatif:
    st.subheader("What if one feature changed?")
    st.write("Pick a feature. The chart shows the predicted price for 30 values between the smallest and the "
             "largest value in the training data, while all other inputs stay as set in the sidebar.")
    feature = st.selectbox("Feature to vary", core.RAW_FEATURES, format_func=lambda f: core.LABELS[f],
                           key="whatif_feature")
    if price is None:
        st.info("Fix the inputs in the sidebar first, then the what-if chart appears.")
    else:
        curve = core.what_if_curve(model, values, feature_names, feature, assets, n=30)
        show_figure(core.what_if_chart(curve, feature, values[feature], price))
        st.markdown(core.describe_what_if(curve, feature))
        if curve["price"].isna().any():
            st.caption("Gaps in the line are impossible combinations (more bedrooms than rooms) and are skipped.")
        with st.expander("Why is the line shaped like steps?"):
            st.write("The model is built from decision trees. A tree answers with a fixed price for each group of "
                     "houses, so the price jumps at certain values and stays flat in between, instead of changing "
                     "smoothly like a straight line. The same reason means the model cannot go beyond the prices "
                     "it has seen: far from the typical range, lines flatten out.")
        with st.expander("Show the 30 values"):
            st.dataframe(curve.rename(columns={feature: core.LABELS[feature], "price": "Predicted price ($)"}))

# ---- 3. map
with tab_map:
    st.subheader("Where are the houses?")
    sample = assets.get("map_sample")
    if not sample:
        st.info("Map data not found in `app_assets.json`. Re-run the Week 4 notebook to create it.")
    else:
        count = len(sample["latitude"])
        st.caption(f"{count:,} randomly chosen California districts, coloured by median house value. "
                   "The large purple dot is the location from your sidebar inputs.")
        st.markdown(core.map_legend())
        show_map(sample, values)

# ---- 4. what drives price
with tab_drivers:
    st.subheader("What drives the price?")
    importance = assets.get("importance")
    if importance:
        st.markdown(core.importance_summary(importance))
        show_figure(core.barh_chart(pd.Series(importance), "Feature importance (permutation, unseen data)",
                                    "Increase in average error when the feature is shuffled ($)", money=True))
    else:
        st.info("Feature importance data not found in `app_assets.json`. Re-run the Week 4 notebook.")

    st.markdown("### What the what-if charts add")
    if price is None:
        st.info("Fix the inputs in the sidebar to see which inputs matter most for your house.")
    else:
        swings = core.feature_swings(model, values, feature_names, assets)
        st.markdown(core.swing_summary(swings))
        show_figure(core.barh_chart(swings, "How much each input can move your estimate",
                                    "Highest minus lowest estimate over the typical range ($)", money=True,
                                    color="#2a9d8f"))
    st.markdown("### How to read this")
    st.markdown(
        "- **Importance** says what the model relies on across *all* houses; the **swing bars** say what matters "
        "for *your* house.\n"
        "- A bigger bar means the feature influences the estimate more. It does **not** prove that changing it "
        "would change a real price (correlation is not causation).\n"
        "- Features that carry similar information (for example latitude, longitude and distance to a city) share "
        "the credit.\n"
        "- The data is from **1990**, so today's prices are very different.")

# ---- 5. compare two houses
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
        show_figure(core.price_histogram(prices_usd, marks))

st.divider()
st.caption("PriceWise · built during the SkillMe Machine Learning Virtual Internship · "
           "data: 1990 California census (scikit-learn California Housing dataset)")
