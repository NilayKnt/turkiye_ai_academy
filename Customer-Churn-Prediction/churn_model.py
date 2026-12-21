import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# 1. Load the data
df = pd.read_csv("customer_churn.csv")
print(df.head())
print(df.isna().sum())
print(df.info())

# 2. Fill missing values
numeric_cols = ["age", "income", "subscription_duration"]
categorical_cols = ["city", "membership_type", "income_bracket"]

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())        # numeric -> median

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])       # categorical -> mode

print("Remaining missing values:", df.isna().sum().sum())

# 3. One-hot encoding (city, membership_type, income_bracket    )
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
print(df_encoded.head())

# 4. Features (X) and target (y)
X = df_encoded.drop(columns="churn")
y = df_encoded["churn"]

# 5. Train / validation / test = 60% / 20% / 20%
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)

X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
print("X_train:", X_train.shape, "X_val:", X_val.shape, "X_test:", X_test.shape)
print("Churn rate:", y_train.mean().round(3), y_val.mean().round(3), y_test.mean().round(3))

# 6. Standardization (fit on the training set only)
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# 7. Train the models
log_reg = LogisticRegression(C=1, max_iter=1000)
log_reg.fit(X_train, y_train)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 8. Compare the models on the validation set
models = {"Logistic Regression": log_reg, "KNN": knn}

for name, model in models.items():
    y_val_pred = model.predict(X_val)
    print(f"--- {name} (Validation) ---")
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_val_pred))
    print("Accuracy :", round(accuracy_score(y_val, y_val_pred), 3))
    print("Precision:", round(precision_score(y_val, y_val_pred), 3))
    print("Recall   :", round(recall_score(y_val, y_val_pred), 3))
    print("F1-score :", round(f1_score(y_val, y_val_pred), 3))

# Validation results (random_state=42):
#
# KNN                     Logistic Regression
# [[111  26]              [[119  18]
#  [ 30  33]]              [ 36  27]]
# Precision: 0.559        Precision: 0.600
# Recall   : 0.524        Recall   : 0.429
# F1-score : 0.541        F1-score : 0.500
#
# Reading the KNN matrix:
# - 111 customers: predicted "stays", they stayed (correct)
# - 26 customers: predicted "leaves", they stayed (false alarm)
# - 33 customers: predicted "leaves", they left (correct)
# - 30 customers: predicted "stays", they left (missed churn)
#
# Comparison:
# - KNN catches more churners (33 vs 27) but gives more false alarms (26 vs 18).
# - Logistic Regression is more cautious: fewer alerts, but more of them are correct.
# - If losing a customer is costly, KNN (higher recall and F1) is the better choice.
# - If false alarms are costly (e.g. each alert triggers a discount),
#   Logistic Regression (higher precision) is the better choice.
# - For a balanced view, compare F1: KNN is slightly ahead.
# - The difference is small (200 validation rows), so it may be down to chance.

# 9. Evaluate the chosen model (KNN) on the test set - run this only once
y_test_pred = knn.predict(X_test)

print("--- KNN (Test) ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
print("Accuracy :", round(accuracy_score(y_test, y_test_pred), 3))
print("Precision:", round(precision_score(y_test, y_test_pred), 3))
print("Recall   :", round(recall_score(y_test, y_test_pred), 3))
print("F1-score :", round(f1_score(y_test, y_test_pred), 3))