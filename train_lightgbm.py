import pandas as pd
import numpy as np
import lightgbm as lgb

from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score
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


# --------------------------------------------------
# CLASS IMBALANCE
# --------------------------------------------------

positive_count = y_train.sum()
negative_count = len(y_train) - positive_count

scale_pos_weight = negative_count / positive_count

print()
print("Positive training examples:", positive_count)
print("Negative training examples:", negative_count)
print(
    "Scale pos weight:",
    round(scale_pos_weight, 4)
)


# --------------------------------------------------
# LIGHTGBM MODEL
# --------------------------------------------------

print()
print("Training LightGBM...")

model = lgb.LGBMClassifier(
    objective="binary",

    n_estimators=500,
    learning_rate=0.05,

    num_leaves=63,
    max_depth=-1,

    subsample=0.8,
    colsample_bytree=0.8,

    min_child_samples=50,

    reg_alpha=0.1,
    reg_lambda=0.1,

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=2
)


model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_val, y_val)
    ],

    eval_metric="binary_logloss",

    callbacks=[
        lgb.early_stopping(
            stopping_rounds=50,
            verbose=True
        )
    ]
)


print()
print("LightGBM training complete.")


# --------------------------------------------------
# VALIDATION PREDICTIONS
# --------------------------------------------------

print()
print("Generating validation probabilities...")

val_probs = model.predict_proba(
    X_val
)[:, 1]


# --------------------------------------------------
# F0.5 THRESHOLD SEARCH
# --------------------------------------------------

print()
print("Searching threshold for F0.5...")
print()

best_threshold = 0.0
best_f05 = -1.0
best_precision = 0.0
best_recall = 0.0


# Fine-grained threshold search
thresholds = np.arange(
    0.50,
    1.001,
    0.01
)


results = []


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

    results.append(
        (
            threshold,
            precision,
            recall,
            f05
        )
    )

    if f05 > best_f05:

        best_f05 = f05
        best_threshold = threshold
        best_precision = precision
        best_recall = recall


# --------------------------------------------------
# PRINT TOP RESULTS
# --------------------------------------------------

results.sort(
    key=lambda x: x[3],
    reverse=True
)


print("Top threshold results:")
print()

print(
    "Threshold | Precision | Recall | F0.5"
)
print("--------------------------------------")

for threshold, precision, recall, f05 in results[:10]:

    print(
        f"{threshold:9.2f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f05:6.4f}"
    )


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

print()
print("===================================")
print("LIGHTGBM RESULTS")
print("===================================")

print(
    "Best threshold:",
    round(best_threshold, 2)
)

print(
    "Best validation F0.5:",
    round(best_f05, 4)
)

print(
    "Precision:",
    round(best_precision, 4)
)

print(
    "Recall:",
    round(best_recall, 4)
)

print()
print("Feature importance:")
print()

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

for _, row in importance.iterrows():

    print(
        f"{row['feature']:<30} "
        f"{int(row['importance'])}"
    )


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

model.booster_.save_model(
    "dataset/train/lightgbm_model.txt"
)

print()
print("Model saved:")
print("dataset/train/lightgbm_model.txt")

print()
print("===================================")
print("DONE")
print("===================================")