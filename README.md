# California Housing Price Prediction (Linear Regression)

Predicts the median house value for California districts (1990 census block groups)
from 8 numeric demographic/geographic features, using scikit-learn's Linear Regression.

## Files in this project

| File | Description |
|---|---|
| `housing_regression.ipynb` | The full project notebook: data loading, exploration, preprocessing, model training, and evaluation, with explanations at each step. |
| `california_housing.csv` | The dataset, already assembled into the same 8 features + target that `sklearn.datasets.fetch_california_housing()` produces. |
| `README.md` | This file. |

## Dataset

`california_housing.csv` has **20,433 rows** and **9 columns** (8 features + 1 target):

| Column | Description |
|---|---|
| `MedInc` | Median income in the block group (tens of thousands of $) |
| `HouseAge` | Median house age in the block group (years) |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |
| `MedHouseVal` | **Target.** Median house value, in units of $100,000 |

This is built from the same underlying 1990 California census data that
`fetch_california_housing()` uses. It was reconstructed from a public mirror of the raw
source data because the scikit-learn helper's usual download host wasn't reachable in the
environment this project was built in — see the note below. If you have normal internet
access, you can load the canonical version instead with:

```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True)
df = housing.frame
```

That version has 20,640 rows (this CSV has 20,433 — 207 rows with missing bedroom counts
in the raw source were dropped during reconstruction). Either version works with the
notebook; the results in the notebook use the 20,433-row CSV included here.

## How to run

1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
2. Open `housing_regression.ipynb` in Jupyter (or VS Code / JupyterLab) and run all cells
   top to bottom.
3. The notebook already reads `california_housing.csv` directly — no internet connection
   is required to reproduce the results, since the dataset is included in this folder.

## Workflow covered in the notebook

1. **Data loading** — read the dataset into a pandas DataFrame.
2. **Feature explanation** — what each column means and why it's relevant to price.
3. **Exploration** — target distribution, correlation heatmap.
4. **Train/test split** — 80% train / 20% test, fixed random seed for reproducibility.
5. **Preprocessing (scaling)** — `StandardScaler`, fit on train only, applied to both.
6. **Model training** — `LinearRegression` from scikit-learn.
7. **Evaluation** — MSE, RMSE, MAE, R² on the test set, plus predicted-vs-actual and
   residual diagnostic plots.
8. **Deployment considerations** — notes on persisting the scaler+model together, input
   validation, and model drift.

## Results summary

On the held-out test set, the linear regression model achieves:

- **R² ≈ 0.59** — the model explains about 59% of the variance in median house values.
- **RMSE ≈ $75,000**
- **MAE ≈ $54,000**

`MedInc` (median income) is by far the strongest predictor, consistent with the
correlation analysis in the notebook. See the notebook for full discussion, including
known limitations (e.g., the dataset's $500,001 price cap, and the linear model's
inability to capture nonlinear/interaction effects).
