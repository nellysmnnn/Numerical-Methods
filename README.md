# Vehicle Price Estimation

A machine learning project for the service "Ne bit, ne krashen" ("No Accidents, No Repaint"), which is developing an app that estimates the market value of used cars. The goal is a model that predicts price accurately while keeping training and prediction time low.

## Objective

Build models that predict a vehicle's price from its specs and features, and compare **LightGBM** against at least one non-boosting model (**Decision Tree**). The models are judged on three criteria:

- Prediction quality (RMSE, target: below 2500)
- Training time
- Prediction time

## Workflow

1. **Data loading and exploration:** inspect `autos.csv` and its distributions.
2. **Preprocessing:**
   - Drop technical columns that don't affect price (`DateCrawled`, `DateCreated`, `PostalCode`, `LastSeen`) and `NumberOfPictures`, which contains only zeros.
   - Fill missing categorical values with `'Unknown'` and remove duplicates.
   - Remove anomalies: price of 100 or less, registration year outside 1901-2015, zero power, and registration month 0.
   - Check correlations with phik and drop `Brand`, which is almost perfectly correlated with `Model`.
3. **Train/test split:** 75% / 25%, `random_state=42`.
4. **Model training:** scikit-learn pipelines with `RandomizedSearchCV`, scored by RMSE.
5. **Model analysis:** compare RMSE, training time and prediction time.
6. **Final evaluation:** check the selected model on the held-out test set.

## Feature Processing

| Feature group | Columns | Processing |
|---|---|---|
| Categorical (one-hot) | `VehicleType`, `Gearbox`, `Model`, `FuelType` | `OneHotEncoder(handle_unknown='ignore')` |
| Categorical (ordinal) | `Repaired` | Imputer, `OrdinalEncoder` (`yes`, `Unknown`, `no`), imputer |
| Numerical | `RegistrationYear`, `Power`, `Kilometer` | `StandardScaler` |
| Passthrough | `RegistrationMonth` | Unchanged |

All steps are combined in a `ColumnTransformer` and wrapped in a `Pipeline` with the model.

## Models and Tuning

| Model | Tuned hyperparameters |
|---|---|
| `LGBMRegressor` | `n_estimators`: 100, 200, 500; `max_depth`: 3, 5, 7, 10 |
| `DecisionTreeRegressor` | `max_depth`: 5-19; `min_samples_split`: 2-14 |

## Results

Both tuned models meet the quality requirement (cross-validated RMSE below 2500). Comparison from the notebook run:

| Model | RMSE (train) | Train time (s) | Predict time (s) |
|---|---|---|---|
| LightGBM | 1510.55 | 66.48 | 1.88 |
| Decision Tree | 1543.27 | 100.01 | 0.51 |

LightGBM has the lower error and trains faster. The Decision Tree predicts faster. The final test-set RMSE is computed in the last cell of the notebook.

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn (pipelines, `RandomizedSearchCV`, `DecisionTreeRegressor`)
- LightGBM
- matplotlib, seaborn
- phik
- Jupyter Notebook

## Repository Structure

```
.
├── 2372bd1e-1ce6-4b9c-b73e-d1ce7eb59441.ipynb   # Main analysis notebook
├── autos.csv                                    # Dataset (add locally)
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn lightgbm matplotlib seaborn phik jupyter
   ```

4. **Add the data.** Place `autos.csv` in the project root.

5. **Run the notebook**
   ```bash
   jupyter notebook
   ```
   Open the `.ipynb` file and run all cells. Hyperparameter search takes a few minutes.

## Data Description

| Column | Description |
|---|---|
| `Price` | Vehicle price in euros (target) |
| `VehicleType` | Body type |
| `RegistrationYear` | Year of registration |
| `Gearbox` | Gearbox type |
| `Power` | Engine power |
| `Model` | Vehicle model |
| `Kilometer` | Mileage in km |
| `RegistrationMonth` | Month of registration |
| `FuelType` | Fuel type |
| `Brand` | Vehicle brand (dropped, redundant with `Model`) |
| `Repaired` | Whether the vehicle was repaired |
