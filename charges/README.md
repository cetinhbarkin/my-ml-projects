# Charges

-> This .csv file contains the medical charges along with some invididuals' age , bmi , whether they are smoking or not , children they have and the region.

## Dataset

- **File:** `weatherAUS.csv`
- **Rows / columns:** 145460 Rows / 23 columns
- **Source:** https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

## Preprocessing
- Split: train <60%> / validation <20%> / test <20&>
- Missing values: There wasn't any missing values, so nothing is used.
- Numerical columns: MinMaxScaler with no parameters
- Categorical columns: OneHotEncoder(`sparse_output=False`)

## Models

| File | Model | Target |
|---|---|---|
| `linear_regression1.py` | Logistic Regression (1) | `RainTomorrow` |

## Results

| Model | Train R² | Validation R² | Test R² |
|---|---|---|---|
| Linear Regression (1) | 0.7423 | 0.7620 | 0.7585 |

### Linear Regression (1)

Train R²: 0.7423
Val R²  : 0.7620
Test R² : 0.7585

## How to run

### For whichever script, this format is valid. (file_name.py -> use the "file_name")

```bash
pip install -r requirements-file_name.txt
python file_name.py
```

