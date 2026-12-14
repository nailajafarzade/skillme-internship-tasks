# 🏠 PriceWise: California House Price Predictor with What-If Explorer

> Machine Learning Virtual Internship · **SkillMe** · Capstone (Week 4) of the *PriceWise: House Price Prediction App* project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](PASTE_YOUR_COLAB_LINK_HERE)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](PASTE_YOUR_KAGGLE_NOTEBOOK_LINK_HERE)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](PASTE_YOUR_STREAMLIT_APP_LINK_HERE)

🌐 **Live app: PASTE_YOUR_STREAMLIT_APP_LINK_HERE**
🎥 **Demo video (under 90 s): PASTE_YOUR_VIDEO_LINK_HERE**

![PriceWise app](images/app_estimate.png)

---

## 📌 Summary

PriceWise predicts the median house value of a California neighbourhood from 8 inputs (income, house age, rooms, bedrooms, population, household size, latitude, longitude). Over four weeks I built it step by step:

| Week | What I built | Key result |
|---|---|---|
| 1 | Data exploration and a Linear Regression baseline | Test MAE 0.5332 (≈ $53,300 average error) |
| 2 | Tree-based models, cross-validation, overfitting study, feature engineering | **HistGradientBoosting: test MAE 0.3003 (≈ $30,000), R² 0.841, 43.7% better than Week 1** |
| 3 | Streamlit web app with validation and error handling | 9 of 9 automated app tests passed |
| 4 | **What-if explorer, map, plain-language explanations, polished layout** | `___` of `___` automated app tests passed |

> The model estimates the *typical* house of a neighbourhood. It is a learning project based on **1990 census data**, not a real appraisal.

## ✨ Features of the final app

* **💰 Estimate:** instant price estimate with the model's typical error and a histogram showing where it falls among all California prices
* **🔀 What-if explorer:** pick a feature and see how the predicted price changes across its full range (30 values), with your current value marked and a plain-language summary
* **🗺️ Map:** 2,000 California districts coloured by price, plus your location
* **🔍 What drives price?:** feature importance and per-house "swing" bars explained in plain words
* **⚖️ Compare two houses:** two estimates side by side
* **Sidebar inputs** with sensible limits from the training data, and presets (Los Angeles, Bay Area, luxury coastal, inland town)
* **Validation:** impossible input (more bedrooms than rooms, coordinates outside California) shows an error and no estimate; unusual input shows a warning
* **Clean error handling:** a missing model file shows a clear message instead of a crash

## 📸 Screenshots

| What-if explorer | Map | What drives price? |
|---|---|---|
| ![What-if](images/app_whatif.png) | ![Map](images/app_map.png) | ![Drivers](images/app_drivers.png) |

---

## 🔀 How the what-if explorer works

`what_if_curve()` in `pricewise_core.py` takes the current inputs, varies **one** feature across **30 values between its training minimum and maximum**, and returns the predicted price for each value. All 30 rows are built as **one DataFrame** and predicted with **one** `model.predict` call, which is about `___`x faster than 30 separate calls (identical results, checked in the notebook). Combinations that are impossible (more bedrooms than rooms) are left out of the line.

![What-if for median income](images/04_what_if_median_income.png)

**Why are the lines step-shaped?** The model is made of decision trees. A tree gives a fixed price to each group of houses, so the price jumps at certain values and stays flat in between, unlike a straight line from a linear model. Trees also cannot predict beyond the prices they saw in training, so lines flatten at the extremes.

![Tree model vs linear model](images/06_step_shape_vs_linear.png)

## 🔍 What drives the price?

![Feature importance](images/07_feature_importance.png)

* The most important features are **`___`**, **`___`** and **`___`** (permutation importance on unseen data).
* **Location** (latitude, longitude, distance to big cities) together accounts for about **`___`%** of the importance.
* In the what-if charts, the price **`___`** as median income grows. For a typical house, the input that moves the estimate most is **`___`** (a swing of about $`___`).
* Importance is **not causation**: it shows what the model relies on, not what would happen to a real price.

## 🗺️ Map

2,000 randomly chosen districts are drawn with `st.map`, coloured by price (🔵 under $150K · 🟢 $150K to $300K · 🟠 $300K to $450K · 🔴 over $450K) and rendered in a few milliseconds. The large purple dot is the location from the sidebar.

![Map sample](images/09_map_sample.png)

---

## 📊 Model results (Week 2)

**5-fold cross-validation on the training data** (MAE in $100k, lower is better)

| Model | CV MAE, original 8 features | CV MAE, + engineered features |
|---|---|---|
| Linear Regression | 0.5291 | 0.4826 |
| Decision Tree (best depth = 10) | 0.4336 | 0.4061 |
| Random Forest (`n_estimators=100, max_depth=12`) | 0.3486 | 0.3302 |
| Random Forest (tuned) | – | 0.3214 |
| **HistGradientBoosting** | – | **0.3053** |

**Final test-set evaluation (used once)**

| | Test MAE | Average error | Test RMSE | Test R² |
|---|---|---|---|---|
| Dummy (always predicts the mean) | 0.9061 | ≈ $90,600 | 1.1449 | -0.000 |
| Week 1 Linear Regression | 0.5332 | ≈ $53,300 | 0.7456 | 0.576 |
| **Final model: HistGradientBoosting** | **0.3003** | **≈ $30,000** | **0.4563** | **0.841** |

**Overfitting study:** an unlimited decision tree had a training MAE of 0.0000 but a test MAE of 0.4547 (it memorised the training data). The test error was lowest at depth 10 (0.4332) and rose again for deeper trees. `DistToMajorCity` (distance to the nearest of LA, SF, San Diego, San Jose) improved the Random Forest's CV error by about 5.3%, while the bedroom-to-room ratio did not help.

---

## 🚀 How to run it

You need Python 3.10 to 3.13.

```bash
git clone https://github.com/nailajafarzade/skillme-internship-tasks.git
cd skillme-internship-tasks/pricewise-week4-github/pricewise-week4
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at `http://localhost:8501`. The folder must contain `app.py`, `pricewise_core.py`, `price_model.joblib`, `feature_names.json`, `app_assets.json` and `requirements.txt`.

> `requirements.txt` pins **scikit-learn** to the version that created the model, because a saved model may not load with a different version.
> To rebuild the model files, run `week4_pricewise_capstone.ipynb` (Colab, Kaggle or locally). It recreates `price_model.joblib`, `feature_names.json` and `app_assets.json`.

## 🧪 Testing

Streamlit's headless `AppTest` checks that: the app starts; the first price equals the notebook's price; **all 8 features** in the what-if dropdown draw a chart and a summary; the map and the explanation tab appear; impossible input shows an error and no estimate; a missing model file shows a clear error; and a full run is fast. **`___` of `___` tests passed** (see the notebook, section 11).

## 📁 Repository structure

```
pricewise-week4/
├── app.py                              # Streamlit app (sidebar + 5 tabs)
├── pricewise_core.py                   # shared logic: features, validation, prediction, what-if, map
├── price_model.joblib                  # final model
├── feature_names.json                  # exact feature order used in training
├── app_assets.json                     # slider limits, price histogram, 2,000-house map sample, importance
├── requirements.txt
├── week4_pricewise_capstone.ipynb      # development and testing notebook
├── results_week4.json                  # key numbers from the notebook
├── images/                             # charts and screenshots used in this README
└── README.md
```

## ☁️ Deploy (free)

1. Push the folder to a public GitHub repository.
2. On [share.streamlit.io](https://share.streamlit.io) choose *Create app → Deploy a public app from GitHub*, paste the link to `app.py`.
3. Under **Advanced settings** choose **Python 3.12** (the default may be too new for the pinned scikit-learn version) and click **Deploy**.

## ⚠️ Limitations

* Based on **1990 California census** data for neighbourhoods (block groups), not individual houses. Today's prices are very different.
* Target prices are **capped at $500,000**, so the model under-predicts expensive areas.
* Tree-based models **cannot extrapolate**: extreme input still gives a normal-looking price, which is why the app warns about unusual values.
* Importance and what-if lines describe the **model's behaviour**, not real-world cause and effect.
* A learning project: the output is an *estimate*, not an appraisal, and must not be used for real decisions.

## 🔜 Possible next steps

* Retrain with current housing data
* Explain single predictions with SHAP values
* Pick the location by clicking on the map

---

**Author:** Naila Jafarzade · [LinkedIn](https://www.linkedin.com/in/naila-jafarzade-589a5338b/) · Built during the Machine Learning Virtual Internship at **SkillMe**
