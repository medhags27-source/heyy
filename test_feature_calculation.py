import duckdb
import pandas as pd
import re
import numpy as np
from rapidfuzz import fuzz, distance


DB_PATH = "dataset/train/candidate_work.duckdb"
INPUT = "dataset/train/v11_feature_base.parquet"
OUTPUT = "dataset/train/test_features_100k.parquet"

BATCH_SIZE = 100_000


def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def tokenize(value):
    value = clean_text(value)
    return set(re.findall(r"[a-z0-9]+", value))


def digit_tokens(value):
    value = clean_text(value)
    return set(re.findall(r"\d+", value))


def calculate_features(df):

    features = []

    for row in df.itertuples(index=False):

        s1_name = clean_text(row.s1_name)
        candidate_name = clean_text(row.candidate_name)

        s1_address = clean_text(row.s1_address)
        candidate_address = clean_text(row.candidate_address)

        # -------------------------
        # NAME FEATURES
        # -------------------------

        name_ratio = fuzz.ratio(
            s1_name,
            candidate_name
        ) / 100.0

        name_wratio = fuzz.WRatio(
            s1_name,
            candidate_name
        ) / 100.0

        name_token_sort = fuzz.token_sort_ratio(
            s1_name,
            candidate_name
        ) / 100.0

        name_token_set = fuzz.token_set_ratio(
            s1_name,
            candidate_name
        ) / 100.0

        name_edit_similarity = (
            1 - (
                distance.Levenshtein.distance(
                    s1_name,
                    candidate_name
                )
                /
                max(len(s1_name), len(candidate_name), 1)
            )
        )

        s1_name_tokens = tokenize(s1_name)
        candidate_name_tokens = tokenize(candidate_name)

        if s1_name_tokens or candidate_name_tokens:
            name_token_overlap = (
                len(s1_name_tokens & candidate_name_tokens)
                /
                max(
                    len(s1_name_tokens | candidate_name_tokens),
                    1
                )
            )
        else:
            name_token_overlap = 0.0

        name_length_diff = abs(
            len(s1_name) - len(candidate_name)
        )

        name_token_count_diff = abs(
            len(s1_name_tokens) -
            len(candidate_name_tokens)
        )

        # -------------------------
        # ADDRESS FEATURES
        # -------------------------

        address_ratio = fuzz.ratio(
            s1_address,
            candidate_address
        ) / 100.0

        s1_address_tokens = tokenize(s1_address)
        candidate_address_tokens = tokenize(candidate_address)

        if s1_address_tokens or candidate_address_tokens:
            address_token_overlap = (
                len(
                    s1_address_tokens &
                    candidate_address_tokens
                )
                /
                max(
                    len(
                        s1_address_tokens |
                        candidate_address_tokens
                    ),
                    1
                )
            )
        else:
            address_token_overlap = 0.0

        s1_digits = digit_tokens(s1_address)
        candidate_digits = digit_tokens(candidate_address)

        if s1_digits or candidate_digits:
            address_digit_overlap = (
                len(s1_digits & candidate_digits)
                /
                max(len(s1_digits | candidate_digits), 1)
            )
        else:
            address_digit_overlap = 0.0

        address_length_diff = abs(
            len(s1_address) -
            len(candidate_address)
        )

        address_token_count_diff = abs(
            len(s1_address_tokens) -
            len(candidate_address_tokens)
        )

        # -------------------------
        # COUNTRY
        # -------------------------

        country_match = int(
            clean_text(row.s1_country)
            ==
            clean_text(row.candidate_country)
        )

        # -------------------------
        # SOURCE
        # -------------------------

        source_indicator = 2 if row.source == "S2" else 3

        features.append([
            name_ratio,
            name_wratio,
            name_token_sort,
            name_token_set,
            name_edit_similarity,
            name_token_overlap,
            name_length_diff,
            name_token_count_diff,
            address_ratio,
            address_token_overlap,
            address_digit_overlap,
            address_length_diff,
            address_token_count_diff,
            country_match,
            source_indicator
        ])

    feature_columns = [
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

    feature_df = pd.DataFrame(
        features,
        columns=feature_columns
    )

    return feature_df


print("Connecting to DuckDB...")

con = duckdb.connect(DB_PATH)

print("Reading first 100,000 candidate pairs...")

df = con.execute(f"""
    SELECT *
    FROM read_parquet('{INPUT}')
    LIMIT {BATCH_SIZE}
""").fetchdf()

print("Rows loaded:", len(df))
print()
print("Calculating 15 features...")

feature_df = calculate_features(df)

# Keep IDs + features
result = pd.concat(
    [
        df[
            [
                "source1_id",
                "candidate_id",
                "source"
            ]
        ].reset_index(drop=True),

        feature_df.reset_index(drop=True)
    ],
    axis=1
)

result.to_parquet(
    OUTPUT,
    index=False
)

print()
print("===================================")
print("SUCCESS!")
print("Rows:", len(result))
print("Features:", len(feature_df.columns))
print()
print("Feature columns:")
for column in feature_df.columns:
    print("-", column)

print()
print("Output:")
print(OUTPUT)
print("===================================")

con.close()