# Weather AUS

Mainly used for models to make them predict whether the tomorrow will rain or not - Target = 'RainTomorrow' -

## Dataset
- File: `weatherAUS.csv`
- Source: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package
- 145460 Rows / 23 columns

## Models

| File | Model | Target |
|---|---|---|
| `logistic_regression1.py` | Logistic Regression (1) | `RainTomorrow` |
| `decision_tree1.py` | Decision Tree Classifier (1) | `RainTomorrow` |

## Results

| Model | Train accuracy | Validation accuracy | Test accuracy |
|---|---|---|---|
| Logistic Regression (1) | 84.96% | 85.26% | 84.06% |
| Decision Tree (1) | 84.61% | 84.29% | 83.26% |

### Logistic Regression (1) – classification report

Train Accuracy: 84.96%
Validation Accuracy: 85.26%
Test Accuracy: 84.06%

```
              precision    recall  f1-score   support

          No       0.86      0.95      0.90     20028
         Yes       0.73      0.48      0.58      5946

    accuracy                           0.84     25974
   macro avg       0.79      0.72      0.74     25974
weighted avg       0.83      0.84      0.83     25974
```

Random guess (test): 49.62%
Always 'No' (test): 77.11%

### Decision Tree (1) – Classification Report

## Decision Tree Classifier Model (1)

Model Train Score: 0.8461%
Model Validation Score: 0.8429%
Model Test Score: 0.8326%

```
              precision    recall  f1-score   support

          No       0.86      0.96      0.91     13583
         Yes       0.72      0.42      0.53      3648

    accuracy                           0.84     17231
   macro avg       0.79      0.69      0.72     17231
weighted avg       0.83      0.84      0.83     17231
```

Random guess (test): 49.62%
Always 'No' (test): 77.11%

## How to run

### logistic_regression1.py
1. Put `weatherAUS.csv` in this folder.
2. install the libraries in requirements-logistic_regression1.txt
3. Run: `python logistic_regression1.py`

### decision_tree1.py
1. Put `weatherAUS.csv` in this folder.
2. install the libraries in requirements-decision_tree1.txt
3. Run: `python decision_tree1.py`

