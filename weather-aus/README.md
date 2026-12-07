# Weather AUS

-> This .csv file contains the weather data based on some of Australia's cities between 2008-12-01 and 2017-06-25 .

[← Back to all projects](../README.md)

## Dataset

- **File:** `weatherAUS.csv`
- **Rows / columns:** 145460 rows, 23 columns
- **Source:** https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

## Preprocessing
- Split: train <year < 2015> / validation <year == 2015> / test <year > 2015>
- Missing values: SimpleImputer(`strategy= "mean"`) for numerical columns, SimpleImputer(`strategy= "most_frequent"`) for categorical columns.  
- Numerical columns: MinMaxScaler with no parameters
- Categorical columns: OneHotEncoder(`handle_unknown='ignore'`,`sparse_output=False`)

## Models

| File | Model | Final settings |
|---|---|---|
| `logistic_regression1.py` | Logistic Regression | `random_state=42`, `penalty=None`, `C=100` |
| `decision_tree1.py` | Decision Tree | `max_depth=9`, `min_samples_leaf=100`, `ccp_alpha=0.00008`, `random_state=42` |
| `random_forest1.ipynb` | Random Forest | `min_samples_split = 50`, `ccp_alpha = 0.00004`, `min_samples_leaf = 5`, `max_features = 0.6`, `n_jobs = -1`, `max_depth=16` |

## Hyperparameter tuning

Overfitting occured during some of the models' training, so I've used loops through the each parameters' values to find the best value, then all parameters are combined in one model.

## Results

| Model | Train accuracy | Validation accuracy | Test accuracy |
|---|---|---|---|
| Logistic Regression (1) | 84.96% | 85.26% | 84.06% |
| Decision Tree (1) | 84.61% | 84.29% | 83.26% |
| Random Forest (1) | 88.14% | 85.51% | 84.30% |

### For Logistic Regression (1)

Train Accuracy: 84.96%
Validation Accuracy: 85.26%
Test Accuracy: 84.06%

```
              precision    recall  f1-score   support

          No       0.85      0.95      0.90     20028
         Yes       0.72      0.44      0.55      5946

    accuracy                           0.83     25974
   macro avg       0.79      0.69      0.72     25974
weighted avg       0.82      0.83      0.82     25974
```

Random guess (test): 49.62%
Always 'No' (test): 77.11%

### Decision Tree Classifier Model (1)

Model Train Score: 84.61%
Model Validation Score: 84.29%
Model Test Score: 83.26%

```
              precision    recall  f1-score   support

          No       0.85      0.95      0.90     20028
         Yes       0.72      0.44      0.55      5946

    accuracy                           0.83     25974
   macro avg       0.79      0.69      0.72     25974
weighted avg       0.82      0.83      0.82     25974
```

Random guess (test): 49.62%
Always 'No' (test): 77.11%

### Random Forest Classifier Model (1)

Model Train Score: 88.14%
Model Validation Score: 85.51%
Model Test Score: 84.30% 

```
              precision    recall  f1-score   support

          No       0.86      0.95      0.90     20028
         Yes       0.74      0.48      0.58      5946

    accuracy                           0.84     25974
   macro avg       0.80      0.72      0.74     25974
weighted avg       0.83      0.84      0.83     25974
```
Random guess (test): 49.62%
Always 'No' (test): 77.11%

## How to run

### For whichever script, this format is valid. (file_name.py -> use the "file_name")

```bash
pip install -r requirements-file_name.txt
python file_name.py
```

