import pandas as pd
from sklearn.linear_model import LogisticRegression

TRAIN_FILE = "dataset/train/train_features.parquet"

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

X = train[FEATURES]
y = train["label"]

print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)

model.fit(X, y)

importance = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": model.coef_[0]
})

importance["abs_coefficient"] = (
    importance["coefficient"].abs()
)

importance = importance.sort_values(
    "abs_coefficient",
    ascending=False
)

print()
print("===================================")
print("LOGISTIC REGRESSION FEATURE IMPORTANCE")
print("===================================")

for _, row in importance.iterrows():
    direction = (
        "positive"
        if row["coefficient"] > 0
        else "negative"
    )

    print(
        f"{row['feature']:<30} "
        f"{row['coefficient']:>10.4f} "
        f"({direction})"
    )

print("===================================")