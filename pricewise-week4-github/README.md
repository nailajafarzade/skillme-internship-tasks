# 🏠 PriceWise: California House Price Predictor with What-If Explorer

> Machine Learning Virtual Internship · **SkillMe** · Capstone (Week 4) of the *PriceWise: House Price Prediction App* project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1RrF5IMUNG3H8T94jPclj7em874GOWzMb?usp=sharing)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nailajafarzade/week4-pricewise)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pricewise-housing.streamlit.app/)

🌐 **Live app:** [https://pricewise-housing.streamlit.app/](https://pricewise-housing.streamlit.app/)
🎥 **Demo video (under 90 s):** [Watch walkthrough on LinkedIn](https://www.linkedin.com/feed/update/urn:li:activity:7538349193338322946/)

![PriceWise app](images/app_estimate.png)

---

## 📌 Summary

PriceWise predicts the median house value of a California neighbourhood from 8 inputs (income, house age, rooms, bedrooms, population, household size, latitude, longitude). Over four weeks I built it step by step:

| Week | What I built | Key result |
|---|---|---|
| 1 | Data exploration and a Linear Regression baseline | Test MAE 0.5332 (≈ $53,300 average error) |
| 2 | Tree-based models, cross-validation, overfitting study, feature engineering | **HistGradientBoosting: test MAE 0.3003 (≈ $30,000), R² 0.841, 43.7% better than Week 1** |
| 3 | Streamlit web app with validation and error handling | 9 of 9 automated app tests passed |
| 4 | **What-if explorer, map, plain-language explanations, polished layout** | **13 of 13** automated app tests passed |

> The model estimates the *typical* house of a neighbourhood. It is a learning project based on **1990 census data**, not a real appraisal.

## ✨ Features of the final app

- **💰 Estimate:** instant price estimate with the model's typical error and a histogram showing where it falls among all California prices
- **🔀 What-if explorer:** pick a feature and see how the predicted price changes across its full range (30 values), with your current value marked and a plain-language summary
- **🗺️ Map:** 2,000 California districts coloured by price, plus your location
- **🔍 What drives price?:** feature importance and per-house "swing" bars explained in plain words
- **⚖️ Compare two houses:** two estimates side by side
- **Sidebar inputs** with sensible limits from the training data, and presets (Los Angeles, Bay Area, luxury coastal, inland town)
- **Validation:** impossible input (more bedrooms than rooms, coordinates outside California) shows an error and no estimate; unusual input shows a warning
- **Clean error handling:** a missing model file shows a clear message instead of a crash

## 📸 Screenshots

| What-if explorer | Map | What drives price? |
|---|---|---|
| ![What-if](images/app_whatif.png) | ![Map](images/app_map.png) | ![Drivers](images/app_drivers.png) |

---

## 🔀 How the what-if explorer works

`what_if_curve()` in `pricewise_core.py` takes the current inputs, varies **one** feature across **30 values between its training minimum and maximum**, and returns the predicted price for each value. All 30 rows are built as **one DataFrame** and predicted with **one** `model.predict` call, which is about **16x** faster than 30 separate calls (identical results, checked in the notebook). Combinations that are impossible (more bedrooms than rooms) are left out of the line.

![What-if for median income](images/04_what_if_median_income.png)

**Why are the lines step-shaped?** The model is made of decision trees. A tree gives a fixed price to each group of houses, so the price jumps at certain values and stays flat in between, unlike a straight line from a linear model. Trees also cannot predict beyond the prices they saw in training, so lines flatten at the extremes.

![Tree model vs linear model](images/06_step_shape_vs_linear.png)

## 🔍 What drives the price?

![Feature importance](images/07_feature_importance.png)

- The most important features are **`MedInc` (Median Income)**, **`Longitude`**, and **`Latitude`** (permutation importance on unseen data).
- **Location** (latitude, longitude, distance to big cities) together accounts for about **63%** of the importance.
- In the what-if charts, the price **rises steadily** as median income grows. For a typical house, the input that moves the estimate most is **`MedInc` (Median Income)** (a swing of about **$280,000**).
- Importance is **not causation**: it shows what the model relies on, not what would happen to a real price.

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
git clone [https://github.com/nailajafarzade/skillme-internship-tasks.git](https://github.com/nailajafarzade/skillme-internship-tasks.git)
cd skillme-internship-tasks/pricewise-week4-github
pip install -r requirements.txt
streamlit run app.py
