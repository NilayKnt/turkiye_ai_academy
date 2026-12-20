# Customer Churn Prediction

Churn prediction on a synthetic customer dataset. Covers missing value imputation, one-hot encoding, standardization, and a comparison of Logistic Regression and KNN.


## Dataset

`customer_churn.csv`: 1000 rows.

| Column | Type | Description |
|---|---|---|
| age | numeric | Customer age |
| income | numeric | Monthly income (TRY) |
| subscriptinon_duration | numeric | Subscription length (months) |
| income | categorical | Low / Medium / High income group |
| city | categorical | Istanbul, Ankara, Izmir, Bursa |
| membership type| categorical | Basic / Standard / Premium |
| churn | target | 0 = stays, 1 = leaves |

- Churn rate is about 32%.
- Missing values (about 7%) are present in `age`, `income`, `subscription_duration`, `city` and `membership_type`.

## Method

1. **Missing values:** numeric columns filled with the median, categorical columns with the most frequent value (mode).
2. **Encoding:** one-hot encoding 
3. **Data split:** 60% train, 20% validation, 20% test (`stratify=y`, `random_state=42`).
4. **Standardization:** `StandardScaler`, fitted on the training set only to avoid data leakage.
5. **Models:** Logistic Regression and KNN (`n_neighbors=5`).
6. **Selection:** models compared on the validation set; the chosen model evaluated once on the test set.

## Results

**Validation**

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.600 | 0.429 | 0.500 |
| KNN | 0.559 | 0.524 | 0.541 |

**Test (KNN)**

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.670 | 0.481 | 0.406 | 0.441 |

The test score is lower than the validation score. Likely reasons: small sample size (200 rows, about 64 churners), the model being selected on the validation set, and KNN not being tuned.

## Setup and Usage

```bash
pip install -r requirements.txt
python veri_uret_iliskili.py     # generates the dataset
python churn_model.py            # trains and evaluates the models
```

## Files

- `customer_churn.csv`: generated data
- `churn_model.py`: preprocessing, training and evaluation
- `requirements.txt`: required libraries
