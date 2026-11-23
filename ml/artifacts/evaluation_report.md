# Evaluation Report

**Best model:** logistic_regression
**Test samples:** 114
**Positive class:** 1 = benign (0 = malignant)

## Test metrics
| Metric | Value |
|---|---|
| accuracy | 0.8947 |
| precision | 0.9545 |
| recall | 0.875 |
| f1 | 0.913 |
| roc_auc | 0.9805 |

## Cross-validation F1 (train set)
| Model | CV F1 |
|---|---|
| logistic_regression | 0.9536 |
| random_forest | 0.9374 |
| gradient_boosting | 0.9476 |

## Classification report
```
              precision    recall  f1-score   support

   malignant       0.81      0.93      0.87        42
      benign       0.95      0.88      0.91        72

    accuracy                           0.89       114
   macro avg       0.88      0.90      0.89       114
weighted avg       0.90      0.89      0.90       114

```

## Confusion matrix
Rows = true class, columns = predicted class (malignant, benign):
```
[[39  3]
 [ 9 63]]
```

![confusion matrix](confusion_matrix.png)
