<div align="center">

# Machine-Learning Methodology Foundations

### Problem Formulation · Data Understanding · Train/Validation/Test Split · Preprocessing Pipelines · Classification and Regression · Metrics · Cross-Validation · Hyperparameter Tuning · Learning Curves · Target Leakage · Deployment Monitoring

**Machine Learning and Artificial Intelligence Methods — Phase 1**

</div>

---

## Project Objective

Machine learning is not only choosing an algorithm.

A correct workflow is:

```text
problem definition
→
data collection
→
data cleaning
→
train / validation / test split
→
preprocessing
→
baseline model
→
cross-validation
→
hyperparameter tuning
→
independent test evaluation
→
deployment
→
monitoring
```

This repository demonstrates the complete methodology using:

- A robotic safety-event classification task.
- A robot energy-consumption regression task.
- Numeric and categorical features.
- Missing values.
- Outliers.
- Class imbalance.
- Preprocessing pipelines.
- Median imputation.
- Standard scaling.
- One-hot encoding.
- Logistic regression baseline.
- Ridge regression baseline.
- Stratified splitting.
- Five-fold cross-validation.
- Validation-set hyperparameter tuning.
- Independent test-set evaluation.
- Confusion matrix.
- Precision, recall, F1, balanced accuracy, ROC AUC.
- RMSE, MAE, and R².
- Learning curves.
- Target-leakage experiment.
- Figures, animation, CSV results, JSON summary, tests, and 60 questions with answers.

---

# 1. Machine-Learning Methodology

Machine-learning methodology is the disciplined process used to design, train, evaluate, deploy, and monitor a model.

A strong algorithm cannot repair a wrongly defined problem or corrupted dataset.

---

# 2. Problem Formulation

Before collecting data, define:

```text
input
target
task
constraints
evaluation metric
deployment environment
```

---

# 3. Classification

Classification predicts a discrete class.

Examples:

```text
safe / unsafe
fault / no fault
pedestrian / vehicle / background
```

---

# 4. Regression

Regression predicts a continuous value.

Examples:

```text
energy consumption
remaining useful life
position error
temperature
speed
```

---

# 5. Features

Features are model inputs.

Examples in robotics:

- Sensor readings.
- Velocity.
- Acceleration.
- Distances.
- Image descriptors.
- Operating mode.
- Environmental conditions.

---

# 6. Target

The target is the value the model must predict.

A target must be:

- Clearly defined.
- Available during training.
- Measurable.
- Relevant to deployment.
- Free from future information.

---

# 7. Supervised Learning

Supervised learning uses pairs:

```text
input features
+
known target
```

The model learns a mapping:

```text
features
→
target
```

---

# 8. Unsupervised Learning

Unsupervised learning does not use target labels.

Examples:

- Clustering.
- PCA.
- Anomaly structure discovery.
- Representation learning.

---

# 9. Training Set

The training set fits model parameters.

Examples:

- Regression coefficients.
- Decision-tree splits.
- SVM support vectors.
- Neural-network weights.

---

# 10. Validation Set

The validation set supports:

- Hyperparameter selection.
- Model comparison.
- Threshold selection.
- Feature decisions.
- Early stopping.

---

# 11. Test Set

The test set estimates final generalization performance.

It must not guide model design.

Repeated test-set tuning converts the test set into another validation set.

---

# 12. Typical Split

A common split is:

```text
60% training
20% validation
20% testing
```

The best ratio depends on dataset size and application.

---

# 13. Random Split

A random split is appropriate when samples are approximately independent and identically distributed.

It can be invalid for time-series, grouped, or sequential data.

---

# 14. Stratified Split

Stratification preserves class proportions.

It is especially useful for imbalanced classification.

---

# 15. Grouped Split

Samples from the same robot, person, patient, machine, or experiment should sometimes stay in one split.

Otherwise the model may memorize group-specific patterns.

---

# 16. Time-Based Split

For forecasting or changing systems:

```text
train on past
validate on later data
test on newest data
```

Random shuffling may leak future information.

---

# 17. Data Leakage

Data leakage occurs when training uses information unavailable during real deployment.

It produces unrealistically strong evaluation results.

---

# 18. Target Leakage

Target leakage occurs when a feature directly or indirectly contains the answer.

Example:

```text
future failure report
```

used to predict:

```text
current failure
```

---

# 19. Preprocessing Leakage

Incorrect method:

```text
fit scaler on all data
then split
```

Correct method:

```text
split first
fit preprocessing only on training data
```

---

# 20. Pipeline

A pipeline connects:

```text
imputation
→
scaling
→
encoding
→
model
```

During cross-validation, each fold fits preprocessing only on its training portion.

---

# 21. Missing Values

Missing values may come from:

- Sensor dropout.
- Communication loss.
- Data corruption.
- Manual-entry error.
- Inapplicable measurements.

They must be handled deliberately.

---

# 22. Median Imputation

For a numeric feature:

```text
missing value
→
training-set median
```

Median is less sensitive to outliers than mean.

---

# 23. Categorical Imputation

A missing categorical value can be replaced with:

- Most frequent category.
- Explicit unknown category.
- Model-based estimate.

---

# 24. Standard Scaling

For one feature:

```text
z
=
(x-mean)/standard_deviation
```

The mean and standard deviation must come only from training data.

---

# 25. Why Scale Features?

Scaling is important for algorithms based on:

- Distances.
- Dot products.
- Regularization.
- Gradient optimization.

Examples:

- SVM.
- Logistic regression.
- PCA.
- Neural networks.

---

# 26. One-Hot Encoding

A categorical feature becomes binary indicator columns.

Example:

```text
sensor = lidar
sensor = camera
sensor = fusion
```

---

# 27. Unknown Categories

Deployment may contain categories not present during training.

The encoder should handle them safely rather than crash.

---

# 28. Outliers

Outliers may be:

- Real rare events.
- Sensor faults.
- Data-entry errors.
- Distribution tails.

Removing them automatically can destroy important safety information.

---

# 29. Class Imbalance

Class imbalance means one class is much more common.

Example:

```text
safe samples = 72%
unsafe samples = 28%
```

Accuracy alone can become misleading.

---

# 30. Baseline Model

A baseline provides a simple reference.

Examples:

- Majority class.
- Mean target prediction.
- Logistic regression.
- Linear regression.
- Small decision tree.

A complex model should outperform a meaningful baseline.

---

# 31. Model Parameters

Parameters are learned from training data.

Examples:

- Regression weights.
- Tree thresholds.
- SVM coefficients.

---

# 32. Hyperparameters

Hyperparameters are selected by the practitioner.

Examples:

- SVM C.
- Tree depth.
- Number of PCA components.
- Regularization strength.
- Learning rate.

---

# 33. Hyperparameter Tuning

Correct process:

```text
fit on training set
evaluate on validation set
choose configuration
retrain on train + validation
evaluate once on test
```

---

# 34. Cross-Validation

K-fold cross-validation divides data into K folds.

Each fold becomes validation once.

The remaining folds become training.

---

# 35. Stratified K-Fold

Stratified K-fold preserves class proportions in every fold.

It is used in this classification experiment.

---

# 36. Why Cross-Validation?

A single split may be unusually easy or difficult.

Cross-validation estimates:

- Mean performance.
- Variability.
- Sensitivity to data partition.

---

# 37. Accuracy

```text
accuracy
=
correct predictions
/
all predictions
```

Accuracy can hide minority-class failure.

---

# 38. Balanced Accuracy

Balanced accuracy averages recall across classes.

It gives equal importance to each class.

---

# 39. Precision

```text
precision
=
true positives
/
predicted positives
```

High precision means few false alarms.

---

# 40. Recall

```text
recall
=
true positives
/
actual positives
```

High recall means few missed positive cases.

---

# 41. F1 Score

```text
F1
=
2*precision*recall
/
(precision+recall)
```

It balances precision and recall.

---

# 42. Confusion Matrix

A binary confusion matrix contains:

```text
true negative
false positive
false negative
true positive
```

It shows the types of mistakes.

---

# 43. ROC Curve

The ROC curve plots:

```text
true-positive rate
versus
false-positive rate
```

across thresholds.

---

# 44. ROC AUC

ROC AUC measures ranking quality.

```text
0.5
```

is approximately random ranking.

```text
1.0
```

is perfect ranking.

---

# 45. Precision–Recall Curve

The precision–recall curve is often especially informative for imbalanced positive classes.

---

# 46. Decision Threshold

The default classification threshold is often:

```text
0.5
```

Safety-critical applications may lower the threshold to increase recall.

The threshold must be selected using validation data.

---

# 47. RMSE

For regression:

```text
RMSE
=
sqrt(
mean(
prediction error^2
)
)
```

Large errors receive stronger penalty.

---

# 48. MAE

```text
MAE
=
mean(
absolute prediction error
)
```

MAE is easier to interpret and less dominated by large errors than RMSE.

---

# 49. R²

```text
R²
=
1
-
residual variance
/
target variance
```

R² can be negative on unseen data.

---

# 50. Residual

```text
residual
=
true value
-
predicted value
```

Residual plots reveal:

- Nonlinearity.
- Heteroscedasticity.
- Bias.
- Outliers.

---

# 51. Underfitting

Underfitting means the model is too simple or poorly trained.

Symptoms:

- Low training score.
- Low validation score.
- Small train–validation gap.

---

# 52. Overfitting

Overfitting means the model memorizes training-specific patterns.

Symptoms:

- High training score.
- Lower validation score.
- Large train–validation gap.

---

# 53. Learning Curve

A learning curve plots performance versus training-set size.

It helps determine whether more data may improve performance.

---

# 54. High-Bias Learning Curve

Training and validation scores converge at a low value.

Possible actions:

- More expressive features.
- More complex model.
- Less regularization.

---

# 55. High-Variance Learning Curve

Training score is high while validation score is lower.

Possible actions:

- More data.
- Stronger regularization.
- Simpler model.
- Better feature selection.

---

# 56. Data Drift

Data drift means the input distribution changes after deployment.

Example:

```text
new sensor
new environment
new lighting
different robot speed
```

---

# 57. Concept Drift

Concept drift means the relationship between input and target changes.

A once-correct decision boundary may become outdated.

---

# 58. Deployment Monitoring

Monitor:

- Input distributions.
- Missing-value rate.
- Prediction confidence.
- Latency.
- Error rate.
- Class balance.
- Safety incidents.
- Hardware changes.

---

# 59. Reproducibility

Reproducibility requires:

- Fixed random seeds.
- Versioned code.
- Versioned data.
- Saved configurations.
- Logged metrics.
- Repeatable environments.

---

# 60. Main Methodology Rule

```text
The test set is not part of model development.
```

Use it only for final unbiased evaluation.

---

# Generated Results

## Methodology Lifecycle

<p align="center">
<img src="./results/figures/01_ml_methodology_lifecycle.png" width="980">
</p>

## Dataset Overview

<p align="center">
<img src="./results/figures/02_dataset_overview.png" width="980">
</p>

## Hyperparameter Tuning

<p align="center">
<img src="./results/figures/03_hyperparameter_tuning.png" width="920">
</p>

## Classification Evaluation

<p align="center">
<img src="./results/figures/04_classification_evaluation.png" width="980">
</p>

## Cross-Validation

<p align="center">
<img src="./results/figures/05_cross_validation.png" width="950">
</p>

## Learning Curve

<p align="center">
<img src="./results/figures/06_learning_curve.png" width="920">
</p>

## Target Leakage

<p align="center">
<img src="./results/figures/07_target_leakage_study.png" width="920">
</p>

## Regression Evaluation

<p align="center">
<img src="./results/figures/08_regression_evaluation.png" width="950">
</p>

## Metric Summary

<p align="center">
<img src="./results/figures/09_metric_summary.png" width="950">
</p>

## Animation

<p align="center">
<img src="./results/animations/learning_curve_growth.gif" width="900">
</p>

---

# Result Files

```text
results/figures/01_ml_methodology_lifecycle.png
results/figures/02_dataset_overview.png
results/figures/03_hyperparameter_tuning.png
results/figures/04_classification_evaluation.png
results/figures/05_cross_validation.png
results/figures/06_learning_curve.png
results/figures/07_target_leakage_study.png
results/figures/08_regression_evaluation.png
results/figures/09_metric_summary.png
results/animations/learning_curve_growth.gif
results/metrics/classification_split_summary.csv
results/metrics/classification_hyperparameter_tuning.csv
results/metrics/classification_cross_validation.csv
results/metrics/classification_learning_curve.csv
results/metrics/classification_test_metrics.csv
results/metrics/regression_hyperparameter_tuning.csv
results/metrics/regression_cross_validation.csv
results/metrics/regression_test_metrics.csv
results/metrics/target_leakage_study.csv
results/metrics/experiment_summary.json
```

---

# Project Structure

```text
python-machine-learning-methodology-foundations/
├── README.md
├── requirements.txt
├── run.py
├── src/
│   ├── data/
│   │   └── datasets.py
│   ├── methodology/
│   │   └── workflow.py
│   └── analysis/
│       └── learning_curves.py
├── experiments/
│   └── machine_learning_methodology.py
├── tests/
│   └── test_ml_methodology.py
├── results/
│   ├── figures/
│   ├── animations/
│   └── metrics/
└── docs/
    └── exam_notes_ar.md
```

---

# Installation and Run

```bash
git clone https://github.com/suleiman994/Python-Machine-Learning-Methodology-Foundations.git
cd Python-Machine-Learning-Methodology-Foundations
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
pytest -q
```

---

# Questions and Answers

## 1. What is machine-learning methodology?

**Answer:** A structured process for problem formulation, data preparation, modeling, evaluation, deployment, and monitoring.

## 2. What comes before choosing an algorithm?

**Answer:** Defining the problem, target, constraints, and evaluation metric.

## 3. What is classification?

**Answer:** Predicting a discrete category.

## 4. What is regression?

**Answer:** Predicting a continuous value.

## 5. What is a feature?

**Answer:** An input variable used by the model.

## 6. What is the target?

**Answer:** The value the model must predict.

## 7. What is supervised learning?

**Answer:** Learning from input–target pairs.

## 8. What is unsupervised learning?

**Answer:** Learning structure without target labels.

## 9. What is the training set used for?

**Answer:** Fitting model parameters.

## 10. What is the validation set used for?

**Answer:** Model and hyperparameter selection.

## 11. What is the test set used for?

**Answer:** Final unbiased generalization evaluation.

## 12. Should the test set guide tuning?

**Answer:** No.

## 13. Why use stratified splitting?

**Answer:** To preserve class proportions.

## 14. When should time-based splitting be used?

**Answer:** For forecasting or temporally changing systems.

## 15. What is group leakage?

**Answer:** Closely related samples from one group appearing in multiple splits.

## 16. What is data leakage?

**Answer:** Training with information unavailable during deployment.

## 17. What is target leakage?

**Answer:** A feature directly or indirectly contains the answer.

## 18. Why split before preprocessing?

**Answer:** To prevent validation or test information from affecting fitted transformations.

## 19. What is a pipeline?

**Answer:** A connected sequence of preprocessing and model steps.

## 20. Why is a pipeline useful in cross-validation?

**Answer:** Each fold fits preprocessing only on its training samples.

## 21. What is median imputation?

**Answer:** Replacing missing numeric values with the training median.

## 22. Why use median instead of mean?

**Answer:** Median is more robust to outliers.

## 23. What is one-hot encoding?

**Answer:** Converting categories into binary indicator columns.

## 24. Why scale features?

**Answer:** To make feature magnitudes comparable for scale-sensitive algorithms.

## 25. What is standard scaling?

**Answer:**

```text
z=(x-mean)/standard_deviation
```

## 26. Where must scaling statistics come from?

**Answer:** Training data only.

## 27. What is class imbalance?

**Answer:** One class has substantially more samples than another.

## 28. Why can accuracy be misleading?

**Answer:** A model can predict only the majority class and still appear accurate.

## 29. What is balanced accuracy?

**Answer:** Average recall across classes.

## 30. What is precision?

**Answer:** Fraction of predicted positives that are correct.

## 31. What is recall?

**Answer:** Fraction of actual positives detected.

## 32. What is F1?

**Answer:** Harmonic mean of precision and recall.

## 33. What is a confusion matrix?

**Answer:** Counts of correct and incorrect predictions by class.

## 34. What is ROC AUC?

**Answer:** Threshold-independent ranking performance.

## 35. What curve is often useful for imbalanced positives?

**Answer:** Precision–recall curve.

## 36. What is a model parameter?

**Answer:** A value learned from training data.

## 37. What is a hyperparameter?

**Answer:** A configuration selected before or during model development.

## 38. Give one logistic-regression hyperparameter.

**Answer:** Regularization parameter C.

## 39. What is cross-validation?

**Answer:** Repeated training and validation over different folds.

## 40. Why use five folds?

**Answer:** It provides several validation estimates with moderate computational cost.

## 41. What is RMSE?

**Answer:** Square root of mean squared regression error.

## 42. What is MAE?

**Answer:** Mean absolute regression error.

## 43. What is R²?

**Answer:** Fraction of target variance explained relative to a mean baseline.

## 44. Can R² be negative?

**Answer:** Yes, on poorly generalized unseen data.

## 45. What is a residual?

**Answer:** True value minus predicted value.

## 46. What is underfitting?

**Answer:** The model fails on both training and validation data.

## 47. What is overfitting?

**Answer:** Strong training performance but weaker unseen-data performance.

## 48. What is a learning curve?

**Answer:** Model score versus training-set size.

## 49. What indicates high bias?

**Answer:** Training and validation scores converge at a low value.

## 50. What indicates high variance?

**Answer:** A large persistent gap between training and validation scores.

## 51. Can more data fix high variance?

**Answer:** Often yes.

## 52. Does more data always fix high bias?

**Answer:** Usually not by itself.

## 53. What is data drift?

**Answer:** Change in the input distribution after deployment.

## 54. What is concept drift?

**Answer:** Change in the input–target relationship.

## 55. What should be monitored after deployment?

**Answer:** Inputs, missing values, performance, confidence, latency, drift, and safety events.

## 56. Why save random seeds?

**Answer:** To support reproducibility.

## 57. Why version datasets?

**Answer:** To know exactly which data produced a model.

## 58. Why use a baseline?

**Answer:** To verify that a complex model provides real improvement.

## 59. What is the most dangerous result in this project?

**Answer:** The target-leakage model appears nearly perfect but is invalid.

## 60. What is the next topic?

**Answer:** Regression algorithms and evaluation.

---

# Series Roadmap

- [x] Phase 1: Machine-learning methodology foundations
- [ ] Phase 2: Regression algorithms
- [ ] Phase 3: Support Vector Machines
- [ ] Phase 4: Decision trees and ensemble methods
- [ ] Phase 5: Principal Component Analysis
- [ ] Phase 6: Naive Bayes classification
- [ ] Phase 7: Classical machine-learning comparison project
- [ ] Phase 8: Reinforcement-learning foundations
- [ ] Phase 9: Reinforcement learning for robotic planning
- [ ] Phase 10: Integrated AI planning project for a highly automated robotic system
