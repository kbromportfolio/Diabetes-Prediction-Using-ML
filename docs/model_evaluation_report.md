# Model Evaluation Report

## Data and evaluation design

The model was trained on 595 records and evaluated on 149 held-out records using the fixed stratified 80/20 split (random state 42). Model selection used five-fold cross-validation on the training partition; the held-out test partition was reserved until final evaluation.

## Cross-validation comparison

| Model | ROC-AUC Mean | ROC-AUC Std | Accuracy | Balanced Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Support vector machine | 0.835 | 0.044 | 0.758 | 0.757 | 0.618 | 0.752 | 0.678 |
| Logistic regression | 0.830 | 0.068 | 0.748 | 0.740 | 0.609 | 0.717 | 0.659 |
| Random forest | 0.817 | 0.053 | 0.738 | 0.723 | 0.602 | 0.678 | 0.636 |
| Naive Bayes | 0.810 | 0.057 | 0.739 | 0.699 | 0.629 | 0.574 | 0.600 |
| Gradient boosting | 0.808 | 0.059 | 0.741 | 0.696 | 0.639 | 0.554 | 0.592 |
| K-nearest neighbors | 0.784 | 0.045 | 0.738 | 0.701 | 0.621 | 0.585 | 0.602 |
| Decision tree | 0.727 | 0.067 | 0.677 | 0.665 | 0.523 | 0.628 | 0.570 |
| Dummy baseline | 0.500 | 0.000 | 0.661 | 0.500 | 0.000 | 0.000 | 0.000 |

## Held-out test comparison

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.765 | 0.756 | 0.638 | 0.725 | 0.679 | 0.814 |
| Gradient boosting | 0.738 | 0.679 | 0.658 | 0.490 | 0.562 | 0.813 |
| Support vector machine | 0.738 | 0.740 | 0.594 | 0.745 | 0.661 | 0.812 |
| Logistic regression | 0.745 | 0.726 | 0.618 | 0.667 | 0.642 | 0.804 |
| K-nearest neighbors | 0.752 | 0.703 | 0.667 | 0.549 | 0.602 | 0.787 |
| Naive Bayes | 0.725 | 0.673 | 0.619 | 0.510 | 0.559 | 0.766 |
| Decision tree | 0.705 | 0.719 | 0.549 | 0.765 | 0.639 | 0.751 |
| Dummy baseline | 0.658 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |

## Selected model

The selected classifier is **Support vector machine**.

| Metric | Held-out result |
|---|---:|
| Accuracy | 0.738 |
| Balanced accuracy | 0.740 |
| Precision | 0.594 |
| Recall | 0.745 |
| F1-score | 0.661 |
| ROC-AUC | 0.812 |

### Confusion matrix

- True negatives: 72
- False positives: 26
- False negatives: 13
- True positives: 38

### Classification report

```text
              precision    recall  f1-score   support

           0      0.847     0.735     0.787        98
           1      0.594     0.745     0.661        51

    accuracy                          0.738       149
   macro avg      0.720     0.740     0.724       149
weighted avg      0.760     0.738     0.744       149
```

![Confusion matrix](../reports/figures/confusion_matrix.png)

![ROC curve](../reports/figures/roc_curve.png)

## Interpretation

The support vector machine had the highest mean cross-validation ROC-AUC and was refitted on the full training partition. Its held-out metrics provide an unbiased estimate of final performance. Recall is particularly important for this educational diabetes prediction use case because false negatives mean a person who may have diabetes could be missed.

This project is educational and is not a substitute for clinical diagnosis or professional medical advice.

## Results

The support vector machine was selected on cross-validation ROC-AUC. It exceeded
the dummy baseline and every compared candidate under held-out ROC-AUC, while
random forest produced the highest held-out accuracy and ROC-AUC in the
candidate-held-out table. The held-out SVM recall of 0.745 was the second
highest among modeled candidates and its balanced accuracy was 0.740.

## Limitations

The held-out estimate comes from one 149-record partition. It does not establish
generalization to an external population or provide confidence intervals,
calibration performance, subgroup performance, or prospective validation.
Repeated and imputed source records, a limited sample, and absent clinical
provenance may cause optimistic or biased estimates. The model threshold and
probability output have not been clinically calibrated.

## Conclusions

The SVM is a reasonable portfolio-classifier candidate for this dataset, but it
is not validated for diagnosis. Its 0.745 recall and 13 held-out false negatives
show that it can miss diabetes outcomes despite useful ranking performance.
Future work should use external validation, missingness indicators, threshold
analysis, calibration, subgroup auditing, and clinician-reviewed deployment
criteria before any clinical consideration.
