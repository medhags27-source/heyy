import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score,
    classification_report
)


TRAIN_FILE = "dataset/train/train_features.parquet"
VAL_FILE = "dataset/train/val_features.parquet"


FEATURES = [
    "name_ratio",
    "name_wratio",
    "name_token_sort",
    "name_token_set",
    "name_edit_similarity",
    "name_token_overlap",
    "name_length_diff",
    "name_token_count_diff",
    "address_ratio",
    "address_token_overlap",
    "address_digit_overlap",
    "address_length_diff",
    "address_token_count_diff",
    "country_match",
    "source_indicator"
]


print("Loading training data...")
train = pd.read_parquet(TRAIN_FILE)

print("Loading validation data...")
val = pd.read_parquet(VAL_FILE)

print()
print("Train rows:", len(train))
print("Validation rows:", len(val))

X_train = train[FEATURES]
y_train = train["label"]

X_val = val[FEATURES]
y_val = val["label"]

print()
print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)

model.fit(X_train, y_train)

print("Training complete.")

print()
print("Generating validation probabilities...")

val_probs = model.predict_proba(X_val)[:, 1]


print()
print("===================================")
print("LOGISTIC REGRESSION RESULTS")
print("===================================")


thresholds = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90
]

best_threshold = None
best_f05 = -1

print()
print("Threshold | Precision | Recall | F0.5")
print("--------------------------------------")

for threshold in thresholds:

    predictions = (
        val_probs >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f05 = fbeta_score(
        y_val,
        predictions,
        beta=0.5,
        zero_division=0
    )

    print(
        f"{threshold:8.2f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f05:6.4f}"
    )

    if f05 > best_f05:
        best_f05 = f05
        best_threshold = threshold


print()
print("===================================")
print("BEST BASELINE")
print("===================================")
print("Best threshold:", best_threshold)
print("Best validation F0.5:", round(best_f05, 4))
print("===================================")