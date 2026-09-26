import pandas as pd
import lightgbm as lgb
from sklearn.metrics import confusion_matrix

MODEL_PATH = "dataset/train/lightgbm_model.txt"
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

print("Loading validation data...")
df = pd.read_parquet(VAL_PATH)

print("Loading LightGBM model...")
model = lgb.Booster(model_file=MODEL_PATH)

print("Generating predictions...")
probs = model.predict(df[FEATURES])

df["probability"] = probs
df["prediction"] = (probs >= THRESHOLD).astype(int)

# False positives
fp = df[(df["prediction"] == 1) & (df["label"] == 0)].copy()

# False negatives
fn = df[(df["prediction"] == 0) & (df["label"] == 1)].copy()

print("\n===================================")
print("LIGHTGBM ERROR ANALYSIS")
print("===================================")

print(f"Threshold: {THRESHOLD}")
print(f"False positives: {len(fp):,}")
print(f"False negatives: {len(fn):,}")

print("\nTop FALSE POSITIVES:")
print(
    fp.sort_values("probability", ascending=False)[
        [
            "source1_id",
            "candidate_id",
            "probability",
            "name_ratio",
            "name_wratio",
            "name_token_set",
            "address_ratio",
            "address_token_overlap",
            "address_digit_overlap",
            "country_match"
        ]
    ].head(20).to_string(index=False)
)

print("\nTop FALSE NEGATIVES:")
print(
    fn.sort_values("probability", ascending=False)[
        [
            "source1_id",
            "candidate_id",
            "probability",
            "name_ratio",
            "name_wratio",
            "name_token_set",
            "address_ratio",
            "address_token_overlap",
            "address_digit_overlap",
            "country_match"
        ]
    ].head(20).to_string(index=False)
)

fp.to_csv("dataset/train/lightgbm_false_positives.csv", index=False)
fn.to_csv("dataset/train/lightgbm_false_negatives.csv", index=False)

print("\nSaved:")
print("dataset/train/lightgbm_false_positives.csv")
print("dataset/train/lightgbm_false_negatives.csv")