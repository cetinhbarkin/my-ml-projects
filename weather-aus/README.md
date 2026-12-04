# Weather AUS

## Dataset
- File: `weatherAUS.csv`
- Source: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package
- 145460 Rows / 23 columns

## Models
File - Model - Target Column
`lr_target_raintomorrow.py` - Logistic Regression Model - `RainTomorrow` |

## Results
Validation Accuracy: 85.21%
Test Accuracy: 83.93%
              precision    recall  f1-score   support

          No       0.87      0.93      0.90     20028
         Yes       0.70      0.53      0.60      5946

    accuracy                           0.84     25974
   macro avg       0.78      0.73      0.75     25974
weighted avg       0.83      0.84      0.83     25974

Random guess (test): 49.62%
Always 'No' (test): 77.11%

## How to run
1. Put `weatherAUS.csv` in this folder.
2. Install the libraries: `pip install pandas numpy plotly matplotlib seaborn scikit-learn`
3. Run: `python lr_target_raintomorrow.py`
