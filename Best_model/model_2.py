import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Load the dataset from CSV
df = pd.read_csv("model2.csv")

# Define numeric and categorical feature columns
numeric_cols = ["age", "income", "subscription_duration"]
categorical_cols = ["city", "membership_type", "income_bracket"]

# Optional: engineer bins before splitting (if you want them in X)
# Bin continuous age into Turkish category labels
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 29, 44, 59, 120],
    labels=["Young", "Adult", "Middle-Aged", "Senior"],
)
# Bin subscription duration into tenure buckets
df["tenure_group"] = pd.cut(
    df["subscription_duration"],
    bins=[0, 12, 36, 120],
    labels=["New", "Medium", "Loyal"],
)
# Combine original categorical columns with engineered bin columns
cat_with_bins = categorical_cols + ["age_group", "tenure_group"]

# Drop rows with missing target if any exist
df = df.dropna(subset=["churn"])

# Separate features (X) and target variable (y)
X = df[numeric_cols + cat_with_bins]
y = df["churn"]

# 60 / 20 / 20 split first (no leakage)
# First split off 20% for the held-out test set, stratified by target
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Split the remaining 80% into 60% train and 20% validation (0.25 * 0.8 = 0.2)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

# Preprocessing pipeline for distance-based models (median imputation + scaling for numeric)
scaled_preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ]), cat_with_bins),
])

# Preprocessing pipeline for tree-based models (no feature scaling needed)
tree_preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ]), cat_with_bins),
])

# Define candidate models, pipelines, and hyperparameter search spaces
models_and_params = {
    "knn": {
        "pipeline": Pipeline([
            ("prep", scaled_preprocess),
            ("model", KNeighborsClassifier()),
        ]),
        "grid_params": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__metric": ["euclidean", "manhattan"],
        },
        "random_params": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__metric": ["euclidean", "manhattan"],
        },
    },
    "Decision Tree": {
        "pipeline": Pipeline([
            ("prep", tree_preprocess),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]),
        "grid_params": {
            "model__max_depth": [2, 3, 4, 5, None],
            "model__min_samples_split": [2, 4, 6],
            "model__criterion": ["gini", "entropy"],
        },
        "random_params": {
            "model__max_depth": [2, 3, 4, 5, None],
            "model__min_samples_split": [2, 4, 6],
            "model__criterion": ["gini", "entropy"],
        },
    },
}

# Collect cross-validation and validation results across models and search methods
results = []
for model_name, item in models_and_params.items():
    # Exhaustive grid search on the training split
    grid_search = GridSearchCV(
        item["pipeline"], item["grid_params"], cv=3, scoring="accuracy", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    # Evaluate best grid-search estimator on the validation split
    val_acc = accuracy_score(y_val, grid_search.best_estimator_.predict(X_val))

    # Randomized hyperparameter search on the training split
    random_search = RandomizedSearchCV(
        item["pipeline"],
        item["random_params"],
        n_iter=10,
        cv=3,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    # Evaluate best randomized-search estimator on the validation split
    rand_val_acc = accuracy_score(y_val, random_search.best_estimator_.predict(X_val))

    # Record summary metrics for both search strategies
    results.extend([
        {
            "model": model_name,
            "yontem": "grid_search",
            "cv_score": round(grid_search.best_score_, 3),
            "val_score": round(val_acc, 3),
            "params": str(grid_search.best_params_),
        },
        {
            "model": model_name,
            "yontem": "random_search",
            "cv_score": round(random_search.best_score_, 3),
            "val_score": round(rand_val_acc, 3),
            "params": str(random_search.best_params_),
        },
    ])

# Display comparison table of all runs
result_df = pd.DataFrame(results)
print(result_df)

# Final single check on X_test using the best overall estimator on validation
best_est = max(
    [
        (accuracy_score(y_val, grid_search.best_estimator_.predict(X_val)), grid_search.best_estimator_)
        # or track each fitted search object in a list
    ],
    key=lambda t: t[0],
)[1]
# Report final test accuracy and confusion matrix
print("Final Test Accuracy:", round(accuracy_score(y_test, best_est.predict(X_test)), 3))
print("Final Confusion Matrix:\n", confusion_matrix(y_test, best_est.predict(X_test)))
