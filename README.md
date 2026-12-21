# Customer Churn Prediction

## Project Overview

This project aims to predict customer churn using machine learning classification algorithms. It analyzes customer information such as age, income, subscription duration, city, membership type, and income bracket to determine whether a customer is likely to leave the service.

The project compares different machine learning models and hyperparameter optimization techniques to identify the best-performing model.

## Dataset

The dataset is loaded from `model2.csv`.

The following features are used:

### Numerical Features
- `age`: Customer's age.
- `income`: Customer's income.
- `subscription_duration`: Duration of the customer's subscription.

### Categorical Features
- `city`: Customer's city.
- `membership_type`: Customer's membership category.
- `income_bracket`: Customer's income category.

### Target Variable
- `churn`: Indicates whether the customer has left the service.

## Data Preprocessing and Feature Engineering

The following preprocessing steps are applied:

- Missing target values are removed.
- Numerical missing values are filled using median imputation.
- Categorical missing values are filled using the most frequent value.
- Categorical features are converted into numerical representations using One-Hot Encoding.
- Numerical features are standardized for the K-Nearest Neighbors algorithm.

### Feature Engineering

Two additional categorical features are created:

**Age Group**
- Young
- Adult
- Middle-aged
- Senior

**Tenure Group**
- New
- Medium
- Loyal

These features help the models identify potential patterns in customer behavior.

## Train, Validation, and Test Split

The dataset is divided into three separate subsets:

- **Training Set (60%)**: Used to train the models and perform hyperparameter optimization.
- **Validation Set (20%)**: Used to evaluate and compare the optimized models.
- **Test Set (20%)**: Used for the final model evaluation.

Stratified sampling is applied to maintain the target variable's class distribution across all subsets.

## Machine Learning Algorithms

Two classification algorithms are implemented:

### 1. K-Nearest Neighbors (KNN)

KNN predicts customer churn based on the similarity between customers.

Hyperparameters:
- Number of neighbors: 3, 5, 7, 9
- Distance metrics: Euclidean, Manhattan

Feature scaling is applied because KNN is distance-based.

### 2. Decision Tree Classifier

Decision Tree creates decision rules based on customer characteristics to classify potential churn.

Hyperparameters:
- Maximum depth: 2, 3, 4, 5, None
- Minimum samples split: 2, 4, 6
- Splitting criteria: Gini, Entropy

Feature scaling is not required for this algorithm.

## Hyperparameter Optimization

Two optimization techniques are used:

### Grid Search

Grid Search evaluates all possible combinations of the specified hyperparameters using 3-fold cross-validation.

### Randomized Search

Randomized Search evaluates 10 randomly selected hyperparameter combinations using 3-fold cross-validation.

Both methods use accuracy as the evaluation metric.

## Model Evaluation

The models are evaluated using the following metrics:

- **Cross-Validation Accuracy:** Measures average model performance during cross-validation.
- **Validation Accuracy:** Measures performance on the validation dataset.
- **Test Accuracy:** Measures final model performance on unseen test data.
- **Confusion Matrix:** Shows the number of correct and incorrect classifications.

The results of Grid Search and Randomized Search are displayed in a comparison table.

## Technologies and Libraries

The project is developed using Python and the following libraries:

- Pandas
- Scikit-learn
- NumPy

Main Scikit-learn modules:
- ColumnTransformer
- Pipeline
- SimpleImputer
- StandardScaler
- OneHotEncoder
- KNeighborsClassifier
- DecisionTreeClassifier
- GridSearchCV
- RandomizedSearchCV
- train_test_split
- accuracy_score
- confusion_matrix

## Installation and Usage

### 1. Install the required libraries

```bash
pip install pandas scikit-learn numpy
```


### 4. View the results

The program displays:
- Comparison of Grid Search and Randomized Search results.
- Cross-validation accuracy scores.
- Validation accuracy scores.
- Best hyperparameters.
- Final test accuracy.
- Confusion matrix.

## Project Goal

The main goal of this project is to compare K-Nearest Neighbors and Decision Tree classification algorithms, investigate the effects of different hyperparameter optimization methods, and evaluate their performance in predicting customer churn.
