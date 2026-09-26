import pandas as pd
import lightgbm as lgb
from sklearn.metrics import precision_score, recall_score, fbeta_score

MODEL_PATH = "dataset/train/lightgbm_model.txt"
TRAIN_PATH = "dataset/train/train_features.parquet"
VAL_PATH = "dataset/train/val_features.parquet"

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

THRESHOLD = 0.98

print("Loading model...")
model = lgb.Booster(model_file=MODEL_PATH)

print("Loading training data...")
train = pd.read_parquet(TRAIN_PATH)

print("Loading validation data...")
val = pd.read_parquet(VAL_PATH)

X_train = train[FEATURES]
y_train = train["label"]

X_val = val[FEATURES]
y_val = val["label"]

print("\nGenerating predictions...")

train_prob = model.predict(X_train)
val_prob = model.predict(X_val)

train_pred = (train_prob >= THRESHOLD).astype(int)
val_pred = (val_prob >= THRESHOLD).astype(int)

train_precision = precision_score(y_train, train_pred)
train_recall = recall_score(y_train, train_pred)
train_f05 = fbeta_score(y_train, train_pred, beta=0.5)

val_precision = precision_score(y_val, val_pred)
val_recall = recall_score(y_val, val_pred)
val_f05 = fbeta_score(y_val, val_pred, beta=0.5)

print("\n===================================")
print("LIGHTGBM TRAIN vs VALIDATION")
print("===================================")

print("\nTRAIN")
print(f"Precision: {train_precision:.4f}")
print(f"Recall:    {train_recall:.4f}")
print(f"F0.5:      {train_f05:.4f}")

print("\nVALIDATION")
print(f"Precision: {val_precision:.4f}")
print(f"Recall:    {val_recall:.4f}")
print(f"F0.5:      {val_f05:.4f}")

print("\n===================================")
print("GAP")
print("===================================")
print(f"F0.5 gap: {train_f05 - val_f05:.4f}")