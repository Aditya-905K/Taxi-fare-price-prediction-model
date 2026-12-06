# Taxi Fare Prediction: Linear vs Polynomial Regression
 
A machine learning project that predicts taxi trip prices and compares a **linear regression baseline** against a **degree-2 polynomial regression** model, including an overfitting check.
 
## Dataset
 
`taxi_trip_pricing.csv`: 1,000 taxi trips with 11 columns.
 
| Type | Columns |
|---|---|
| Numeric | `Trip_Distance_km`, `Passenger_Count`, `Base_Fare`, `Per_Km_Rate`, `Per_Minute_Rate`, `Trip_Duration_Minutes` |
| Categorical | `Time_of_Day`, `Day_of_Week`, `Traffic_Conditions`, `Weather` |
| Target | `Trip_Price` |
 
The data contains about 5% missing values in every column (49 missing target values) and some extreme outliers (for example, prices up to about 332 and distances up to about 146 km).
 
## Approach
 
1. **Exploration:** data types, missing values, duplicates, category counts, distributions, price vs distance/duration scatter plots, box plots by category, and a correlation heatmap.
2. **Target handling:** rows with a missing `Trip_Price` were dropped (not imputed), leaving 951 rows.
3. **Train/test split:** 80/20, `random_state=42`, done **before** imputation to avoid data leakage.
4. **Imputation (fitted on the training set only):** numeric columns use the mean (if |skew| ≤ 0.5) or the median; categorical columns use the mode.
5. **Encoding:** one-hot encoding with `drop_first=True` (14 input features).
6. **Models:**
   - Baseline: `LinearRegression`
   - Polynomial: `PolynomialFeatures(degree=2)` + `LinearRegression` (about 120 expanded features)
7. **Evaluation:** MSE, RMSE and R² on the test set, plus a train-vs-test comparison to check for overfitting.
 
## Results
 
**Test set performance**
 
| Model | MSE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 288.86 | 17.00 | 0.8764 |
| Polynomial Regression (degree 2) | 222.49 | 14.92 | 0.9048 |
 
**Overfitting check**
 
| Model | Train R² | Test R² |
|---|---|---|
| Linear Regression | 0.8577 | 0.8764 |
| Polynomial Regression (degree 2) | 0.9601 | 0.9048 |
 
## Key findings
 
- The degree-2 polynomial model beat the linear baseline: test R² rose from 0.876 to 0.905, and test MSE fell by about 23%.
- The polynomial model shows **moderate overfitting** (training MSE 58.17 vs test MSE 222.49). The linear model shows no such gap, so the overfitting comes from the polynomial features.
- The test set has a wider spread of prices (variance about 2350) than the training set (about 1458), which partly explains the higher test MSE.
 
## Limitations
 
- Results come from a single train/test split, so the improvement should be treated as modest and not definitive.
- Missing feature values were filled with simple statistics, which can distort the price relationship for those rows.
- Outliers were not removed or capped.
 
## Possible improvements
 
- Cross-validation for more reliable estimates
- Regularization (Ridge / Lasso) to reduce overfitting in the polynomial model
- Outlier analysis and handling
- Comparing other polynomial degrees
 
## How to run
 
1. Clone the repository:
```bash
git clone https://github.com/Aditya-905K/Taxi-fare-price-prediction-model.git
cd Taxi-fare-price-prediction-model
```
2. Install the requirements:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```
3. Make sure `taxi_trip_pricing.csv` is in the same folder as the notebook.
4. Open the notebook and run all cells:
```bash
jupyter notebook
```
 
You can also open the notebook in Google Colab and upload the CSV to the session.
 
## Tech stack
 
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
 
## Project structure
 
```
.
├── PolynomialRegression_Model.ipynb    # main notebook
├── taxi_trip_pricing.csv      # dataset
└── README.md
```
 
