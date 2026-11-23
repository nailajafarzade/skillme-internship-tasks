# PriceWise – Week 1: California House Price Model

My first machine learning project. I explore the California Housing dataset, build a simple price model, and check that it beats a simple baseline.

**Notebook:** `pricewise_week1_extended.ipynb` (open in Colab or Kaggle and run all cells)

## What I did

1. Loaded the data with `fetch_california_housing(as_frame=True)` (20,640 districts, 8 features)
2. Explored it with a histogram and scatter plots (price vs income, price vs house age)
3. Split the data: 80% train, 20% test (`test_size=0.2`, `random_state=42`)
4. Built a **baseline** that always predicts the average training price
5. Trained **Linear Regression** and compared it with the baseline using **MAE** on the test set
6. Plotted predicted vs actual prices with a "perfect prediction" line
7. Extra: RMSE and R², coefficients, error analysis, a price map, cross-validation, 5-model comparison, new features, permutation importance

## Results

| Model | Test MAE | Off by about |
|---|---|---|
| Baseline (average price) | 0.906 | $90,607 |
| Linear Regression | 0.533 | $53,320 |
| Hist Gradient Boosting (best model) | 0.310 | $30,960 |

Linear Regression has a lower test MAE than the baseline (41% smaller error), so it learned useful patterns. A stronger model (Hist Gradient Boosting) cuts the error even more.

![Predicted vs actual prices](images/03_predicted_vs_actual.png)

## What is MAE? (plain words)

MAE means **Mean Absolute Error**. For each house, I take the difference between the real price and the predicted price (too high or too low does not matter). Then I take the average of all these differences.

**On average, my Linear Regression prediction is off by about $53,320.** Lower is better.

Prices in this dataset are in units of $100,000, so an MAE of 0.5 means about $50,000.

## RMSE and R² (stretch goal)

For Linear Regression: **MAE 0.533, RMSE 0.746, R² 0.576**.

- **RMSE**: like MAE, but big mistakes count more, so it is the same as or bigger than MAE.
- **R²**: not an error in dollars. It shows how much of the price changes the model explains (1.0 is perfect, 0 is no better than the average). Here the model explains about 58% of the changes.

## Main observations

- **Median income** is the feature most related to price (correlation 0.69).
- **House age** is only weakly related to price (correlation 0.11).
- **Location matters:** expensive districts are on the coast, near big cities.
- **Data limit:** prices are capped at 5.0 ($500,000). 965 districts have this value, so the model cannot learn their real price. On these capped districts the MAE is 1.50, but on the others it is 0.49.

![Price vs median income](images/02_price_vs_income.png)
![Price map](images/04_price_map.png)

## Extra experiments

- **Cross-validation (5 folds):** the Linear Regression MAE is 0.529 with a standard deviation of only 0.005, so the score is stable.
- **Model comparison:** Hist Gradient Boosting (MAE 0.310) and Random Forest (0.328) are much better than Linear Regression (0.533). They can learn non-linear patterns, such as the coast effect.
- **New features:** adding `RoomsPerPerson` and `BedroomRatio` lowered the Linear Regression MAE from 0.533 to 0.486.

![Model comparison](images/05_model_comparison.png)

## Fair testing

- All models learn from the **training set** only.
- Models are compared with cross-validation on the training set.
- The **test set** is used only to report the final scores.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook pricewise_week1_extended.ipynb
```

Or open the notebook in Google Colab / Kaggle and run all cells.

## Next steps

- Tune the best model's settings (hyperparameters)
- Add more features, for example distance to the coast
- Build the PriceWise app

## Tools

Python, pandas, NumPy, matplotlib, scikit-learn
