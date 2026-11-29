# 🏠 PriceWise – Week 2: Better Models and Avoiding Overfitting

> Machine Learning Virtual Internship · **SkillMe** · Week 2 of the *PriceWise: House Price Prediction App* project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/week2_pricewise_overfitting.ipynb)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](PASTE_YOUR_KAGGLE_NOTEBOOK_LINK_HERE)

In Week 1 I built a Linear Regression baseline for California house prices. This week I try tree-based models, compare them fairly with cross-validation, diagnose **overfitting**, engineer new features, and save the best model for the app I will build next.

---

## 📌 Results at a glance

**5-fold cross-validation on the training data (MAE in $100k, lower is better)**

| Model | CV MAE, original 8 features | CV MAE, + engineered features |
|---|---|---|
| Linear Regression | 0.5291 | 0.4826 |
| Decision Tree (best depth = 10) | 0.4336 | 0.4061 |
| Random Forest (`n_estimators=100, max_depth=12`) | 0.3486 | 0.3302 |
| Random Forest (tuned) | – | 0.3214 |
| **HistGradientBoosting (stretch goal)** | – | **0.3053** |

**Final test-set evaluation (used once)**

| | Test MAE | Average error | Test RMSE | Test R² |
|---|---|---|---|---|
| Dummy (always predicts the mean) | 0.9061 | ≈ $90,600 | 1.1449 | -0.000 |
| Week 1 Linear Regression | 0.5332 | ≈ $53,300 | 0.7456 | 0.576 |
| **Final model: HistGradientBoosting** | **0.3003** | **≈ $30,000** | **0.4563** | **0.841** |

**Improvement over Week 1: 43.7% lower MAE.** MAE is in units of $100,000, so 0.30 means about $30,000.

---

## 📈 Key charts

### Overfitting: training vs test error across tree depths
![Depth plot](images/04_tree_depth_train_vs_test.png)

### Model comparison with 5-fold cross-validation
![CV comparison](images/07_cv_model_comparison.png)

### What drives house prices?
![Feature importance](images/09_rf_feature_importance.png)

<details>
<summary>More charts</summary>

| | |
|---|---|
| ![Geo](images/03_geo_map.png) | ![Validation curve](images/05_rf_validation_curve.png) |
| ![Learning curve](images/06_rf_learning_curve.png) | ![Feature engineering](images/08_feature_engineering.png) |
| ![Predicted vs actual](images/11_predicted_vs_actual_residuals.png) | ![Permutation importance](images/13_permutation_importance.png) |

</details>

---

## 🧠 What is overfitting? (my explanation)

Overfitting happens when a model **memorises the training data instead of learning the general pattern**. It looks great on data it has already seen but performs much worse on new data.

In my experiment, a Decision Tree with no depth limit reached a **training MAE of 0.0000** but a **test MAE of 0.4547** (about $45,500). It grew **15,854 leaves for 16,512 training houses**, so it was practically giving almost every house its own rule. That huge gap is the classic sign of overfitting.

The depth plot above tells the story:

| max_depth | Train MAE | Test MAE | Gap |
|---|---|---|---|
| 3 | 0.5887 | 0.5978 | 0.009 |
| 5 | 0.5063 | 0.5223 | 0.016 |
| 10 | 0.3192 | **0.4332** | 0.114 |
| 20 | 0.0230 | 0.4494 | 0.426 |
| None | 0.0000 | 0.4547 | 0.455 |

* **Depth 3 to 5 (underfitting):** the tree is too simple, so both errors are high but almost equal.
* **Depth 10 (sweet spot):** the test error is lowest. Cross-validation on the training data also picked depth 10.
* **Depth 20 / unlimited (overfitting):** the training error drops to almost zero while the test error stops improving and rises slightly, so the gap explodes.

**How I reduced it:** limiting `max_depth`, and using ensembles. A **Random Forest** averages many different trees so their individual mistakes cancel out, and **gradient boosting** builds shallow trees one after another, each correcting the previous ones. All choices were made with cross-validation on the training data. The test set was touched only once, for the final model.

---

## 🔬 What I did

1. **EDA:** target distribution (capped at $500k, 4.8% of districts sit at the cap), correlations, price map of California.
2. **Baselines:** Dummy (mean) model and Week 1 Linear Regression.
3. **Overfitting study:** unlimited tree → `max_depth` sweep (3, 5, 10, 20) → train vs test MAE plot. CV selected depth 10.
4. **Validation and learning curves** for the Random Forest.
5. **5-fold cross-validation** of Linear Regression, best tree and Random Forest (MAE, RMSE, R², fit time).
6. **Feature engineering:** `BedroomRatio = AveBedrms / AveRooms` (required), plus `RoomsPerPerson` and `DistToMajorCity` (distance to the nearest of LA, SF, San Diego, San Jose).
7. **Feature importance:** impurity-based (Random Forest) and permutation-based (final model on unseen data).
8. **Hyperparameter tuning** with a light `RandomizedSearchCV` (best: `max_depth=14, min_samples_leaf=1, max_features=0.7`).
9. **Stretch goal:** `HistGradientBoostingRegressor` beat every Random Forest (CV MAE 0.3053 vs 0.3302 for the required forest) and became the final model.
10. **Error analysis:** predicted vs actual, residuals, error by price quartile.
11. **Saved the final model** with `joblib` plus the feature list.

## 🔑 Main findings

* **Income and location drive prices.** The Random Forest ranks `MedInc` (0.48), `DistToMajorCity` (0.16) and `AveOccup` (0.08) highest. Permutation importance on the final model ranks `Latitude`, `Longitude` and `MedInc` highest.
* **`BedroomRatio` did not help** (CV MAE 0.3486 → 0.3502), but **`DistToMajorCity`** cut the Random Forest's CV error by about **5.3%** (0.3486 → 0.3302 with all engineered features). Location mattered much more than room ratios.
* **The ensemble models clearly beat the single tree and Linear Regression**, and boosting beat the forest.
* **The model struggles with expensive districts:** MAE is 0.507 in the top price quartile versus 0.199 in the cheapest, and it under-predicts the expensive ones (mean residual +0.27), partly because the dataset caps prices at $500k.

---

## 📁 Repository structure

```
.
├── week2_pricewise_overfitting.ipynb   # full analysis (run top to bottom)
├── price_model.joblib                  # saved final model
├── feature_names.json                  # exact feature order used for training
├── results.json                        # key metrics from the notebook
├── images/                             # charts saved by the notebook
├── requirements.txt
└── README.md
```

## ▶️ How to run

**Colab / Kaggle:** open the notebook and run all cells. On Kaggle, enable *Settings → Internet* so the dataset can be downloaded.

**Locally:**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install -r requirements.txt
jupyter notebook week2_pricewise_overfitting.ipynb
```

## 💾 Using the saved model

```python
import json
import joblib
import numpy as np
import pandas as pd

model = joblib.load("price_model.joblib")
features = json.load(open("feature_names.json"))

def add_features(df):
    out = df.copy()
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    cities = [(34.05, -118.24), (37.77, -122.42), (32.72, -117.16), (37.34, -121.89)]
    d = [np.sqrt((out["Latitude"] - la) ** 2 + (out["Longitude"] - lo) ** 2) for la, lo in cities]
    out["DistToMajorCity"] = np.min(d, axis=0)
    return out

house = pd.DataFrame([{"MedInc": 5.0, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.1,
                       "Population": 1500, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25}])

price = model.predict(add_features(house)[features])[0] * 100_000
print(f"Predicted price: ${price:,.0f}")
```

> Use the same scikit-learn version as in `requirements.txt` when loading the model, because `joblib` files are not guaranteed to work across major versions.

## ⚠️ Limitations

* The data comes from the **1990 California census** and describes *districts*, not individual houses.
* The target is **capped at $500,000**.
* This model is for learning purposes and must not be used for real property valuation.

## 🔜 Next steps

* Week 3: wrap the model in an app (Streamlit/Gradio) so anyone can enter house details and get a price estimate.

---

**Author:** Naila Jafarzade · [LinkedIn]([https://www.linkedin.com/in/YOUR_PROFILE](https://www.linkedin.com/in/naila-jafarzade-589a5338b/)) · Built during the Machine Learning Virtual Internship at **SkillMe**
