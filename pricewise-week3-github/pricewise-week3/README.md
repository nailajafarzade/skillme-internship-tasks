# 🏠 PriceWise – Week 3: House Price Web App with Streamlit

> Machine Learning Virtual Internship · **SkillMe** · Week 3 of the *PriceWise: House Price Prediction App* project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18a_TBBpRm05EVO-6jRbPNdyTXBmvFC-Y?usp=sharing)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nailajafarzade/week3-pricewise-streamlit-app)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pricewise-predict.streamlit.app/)

🌐 **Live app: https://pricewise-predict.streamlit.app/**

In Week 2 I trained and saved the best model for California house prices. This week I turned it into an **interactive web app**: the user sets house features with sliders and instantly sees an estimated price, where it falls among all California house prices, and a warning when the input does not make sense.

![PriceWise app](images/app_single.png)

---

## ✨ Features

* **Live predictions:** 8 inputs (sliders and number fields) → estimated price in dollars, updated on every change
* **Sensible limits:** every input is limited to the **minimum and maximum of the training data**
* **Presets:** start from a typical house, Los Angeles, Bay Area, a luxury coastal home or an inland town
* **Price histogram:** all California house prices with a vertical line at the estimate
* **Input validation:** impossible input (more bedrooms than rooms, coordinates outside California) shows an error and **no prediction**; unusual input shows a warning
* **Clean error handling:** a missing or unreadable model file shows a clear message instead of a crash
* **Stretch goal – Compare two houses:** two estimates side by side with both prices on the histogram
* **Honest labelling:** the price is shown as an *estimate* with the model's typical error (about ±$30,000)

## 📸 Screenshots

| Single house | Impossible input | Compare two houses |
|---|---|---|
| ![Single](images/app_single.png) | ![Warning](images/app_warning.png) | ![Compare](images/app_compare.png) |

---

## 🚀 Run it

```bash
git clone https://github.com/nailajafarzade/skillme-internship-tasks.git
cd skillme-internship-tasks/pricewise-week3-github/pricewise-week3
pip install -r requirements.txt
streamlit run app.py
```

The folder must contain: `app.py`, `pricewise_core.py`, `price_model.joblib`, `feature_names.json`, `app_assets.json`, `requirements.txt`.

> `price_model.joblib` and `feature_names.json` come from the Week 2 notebook; `app_assets.json` is created by the Week 3 notebook. If you have no Week 2 files, running the Week 3 notebook rebuilds the identical model.
> Keep the **same scikit-learn version** as the one that created the model. The Week 3 notebook prints the exact pinned line for `requirements.txt`.

## 🧩 How it works

```
sliders (8 raw inputs)
      │
      ▼
validate_inputs ──► errors?  ──► show warning, skip prediction
      │ ok
      ▼
add_features (BedroomRatio, RoomsPerPerson, DistToMajorCity)
      │
      ▼
one-row DataFrame, columns in the exact training order (feature_names.json)
      │
      ▼
model.predict  ×100,000  ──►  st.metric + histogram with the estimate
```

All logic (feature engineering, validation, prediction) is in **`pricewise_core.py`**, which is imported by both `app.py` and the notebook. That guarantees the app and the notebook give the same prediction for the same row.

### Validation rules

| Situation | What the app does |
|---|---|
| Average bedrooms > average rooms | Error, prediction skipped |
| Rooms or bedrooms ≤ 0, missing or non-numeric value | Error, prediction skipped |
| Coordinates outside California | Error, prediction skipped |
| Value outside the training min/max | Warning, estimate shown as unreliable |
| Value outside the 1st–99th percentile | Warning, estimate may be less reliable |
| More than half of all rooms are bedrooms | Warning |
| Estimate near the $500k cap | Info: training prices stop at $500,000 |
| Model, feature list or data file missing / unreadable | Clear error message, app stops cleanly |

---

## 🧪 Testing

**Notebook vs app:** the same 5 test rows give identical predictions in the notebook and in the app code path (largest difference: $0).

**Automated app tests** (Streamlit `AppTest`): **9 of 9 passed.** They check that the app starts, that changing an input changes the prediction, that the app prediction equals the notebook prediction, that impossible input shows an error, and that a missing model file shows a clear error.

**8 input combinations (including extremes):**

| # | Scenario | Result | Predicted price | Note |
|---|---|---|---|---|
| 1 | Typical house (medians) | Predicted | $209,385 | Higher than 60% of districts |
| 2 | Los Angeles area | Predicted | $221,590 | |
| 3 | Luxury coastal home | Predicted | $466,857 | 1 warning (very high income) |
| 4 | Low income, inland | Predicted | $49,200 | 1 warning (unusual income); very low estimate |
| 5 | **Extreme:** all maximum values | Predicted | $296,900 | 7 warnings; lower than the luxury home despite the highest income |
| 6 | **Extreme:** all minimum values | Predicted | $273,710 | 8 warnings; **higher than the typical house** |
| 7 | Impossible: bedrooms > rooms | Skipped | – | Error shown, no prediction |
| 8 | Outlier: 40 people per household | Predicted | $164,421 | 1 warning; price drops about 21% |

![Test scenarios](images/02_test_scenarios.png)

### Odd predictions I noticed

* **All-minimum input predicted $273,710, more than the typical house ($209,385).** That input combines the lowest income with a location in the Pacific Ocean (latitude 32.55, longitude -124.35). The model has never seen such a district and returns a mid-range number.
* **All-maximum input predicted only $296,900**, far below the luxury coastal home ($466,857), even though it has the highest income. The extreme room, bedroom and household-size values confuse the model.
* **A household of 40 people** lowered the estimate by about 21%, which shows how strongly the model reacts to outlier values.
* Tree-based models cannot predict outside the range they saw in training, so even absurd input produces a "normal-looking" number. That is why the app shows warnings for unusual values (7 and 8 warnings in the two extreme scenarios) instead of trusting the output.
* The training data caps prices at $500,000, so the model under-estimates very expensive areas.
* The slider limits come from the training min/max as required, but they include extreme outliers (up to 141.9 rooms and 1,243 people per household), so most of the slider range is unusual and triggers warnings.

---

## 📁 Repository structure

```
pricewise-week3/
├── app.py                                  # Streamlit app
├── pricewise_core.py                       # shared logic: features, validation, prediction
├── price_model.joblib                      # model from Week 2
├── feature_names.json                      # exact feature order used in training
├── app_assets.json                         # slider limits + price histogram data
├── requirements.txt
├── week3_pricewise_streamlit_app.ipynb     # development and testing notebook
├── results_week3.json                      # key numbers from the notebook
├── images/                                 # charts and screenshots
└── README.md
```

## ☁️ Deploy (optional)

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose the repository and `app.py`, and click **Deploy**.
3. Put the public URL in the badge at the top of this README.

## ⚠️ Limitations

* Based on **1990 California census** districts, not individual houses.
* Target prices are **capped at $500,000**.
* A learning project: the output is an *estimate*, not an appraisal, and must not be used for real decisions.

## 🔜 Next steps

* Add map-based location picking instead of latitude/longitude sliders
* Show which features push the estimate up or down (SHAP-style explanations)
* Retrain with newer data

---

**Author:** Naila Jafarzade · [LinkedIn](https://www.linkedin.com/in/naila-jafarzade-589a5338b/) · Built during the Machine Learning Virtual Internship at **SkillMe**
