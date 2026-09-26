import pandas as pd
from sklearn.linear_model import LogisticRegression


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


print("Loading data...")

train = pd.read_parquet(TRAIN_FILE)
val = pd.read_parquet(VAL_FILE)

X_train = train[FEATURES]
y_train = train["label"]

X_val = val[FEATURES]
y_val = val["label"]


print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)

model.fit(X_train, y_train)

print("Generating validation probabilities...")

probs = model.predict_proba(X_val)[:, 1]

val = val.copy()
val["probability"] = probs

# Threshold from our baseline
THRESHOLD = 0.90

val["prediction"] = (
    val["probability"] >= THRESHOLD
).astype(int)


# --------------------------------------------------
# FALSE POSITIVES
# --------------------------------------------------

false_positives = val[
    (val["prediction"] == 1) &
    (val["label"] == 0)
].copy()

false_positives = false_positives.sort_values(
    "probability",
    ascending=False
)


# --------------------------------------------------
# FALSE NEGATIVES
# --------------------------------------------------

false_negatives = val[
    (val["prediction"] == 0) &
    (val["label"] == 1)
].copy()

false_negatives = false_negatives.sort_values(
    "probability",
    ascending=True
)


print()
print("===================================")
print("ERROR ANALYSIS")
print("===================================")

print()
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))


# --------------------------------------------------
# DISPLAY FALSE POSITIVES
# --------------------------------------------------

print()
print("===================================")
print("TOP 15 FALSE POSITIVES")
print("===================================")

fp_columns = [
    "source1_id",
    "candidate_id",
    "source",
    "probability",
    "name_ratio",
    "name_wratio",
    "name_token_sort",
    "name_token_set",
    "name_token_overlap",
    "address_ratio",
    "address_token_overlap",
    "address_digit_overlap",
    "country_match"
]

print(
    false_positives[
        fp_columns
    ].head(15).to_string(index=False)
)


# --------------------------------------------------
# DISPLAY FALSE NEGATIVES
# --------------------------------------------------

print()
print("===================================")
print("TOP 15 FALSE NEGATIVES")
print("===================================")

print(
    false_negatives[
        fp_columns
    ].head(15).to_string(index=False)
)


# --------------------------------------------------
# SAVE FOR INSPECTION
# --------------------------------------------------

false_positives[
    fp_columns
].head(100).to_csv(
    "dataset/train/false_positives.csv",
    index=False
)

false_negatives[
    fp_columns
].head(100).to_csv(
    "dataset/train/false_negatives.csv",
    index=False
)


print()
print("Saved:")
print("dataset/train/false_positives.csv")
print("dataset/train/false_negatives.csv")
print()
print("===================================")