import os
import re
import time
import duckdb
import lightgbm as lgb
import pandas as pd

from rapidfuzz import fuzz, distance


CANDIDATE_FILE = r"..\candidate_pairs_test_v11.parquet"
TEST_DIR = r"..\dataset\test"
MODEL_FILE = r"..\dataset\train\lightgbm_model.txt"

BATCH_SIZE = 10_000


def clean_text(value):
    if pd.isna(value):
        return ""

    value = str(value).lower()
    value = re.sub(r"\s+", " ", value).strip()

    return value


def tokenize(value):
    return set(
        re.findall(
            r"[a-z0-9]+",
            clean_text(value)
        )
    )


def digit_tokens(value):
    return set(
        re.findall(
            r"\d+",
            clean_text(value)
        )
    )


def calculate_features(df):

    features = []

    for row in df.itertuples(index=False):

        s1_name = clean_text(row.s1_name)
        candidate_name = clean_text(row.candidate_name)

        s1_address = clean_text(row.s1_address)
        candidate_address = clean_text(row.candidate_address)

        # NAME

        name_ratio = (
            fuzz.ratio(
                s1_name,
                candidate_name
            ) / 100.0
        )

        name_wratio = (
            fuzz.WRatio(
                s1_name,
                candidate_name
            ) / 100.0
        )

        name_token_sort = (
            fuzz.token_sort_ratio(
                s1_name,
                candidate_name
            ) / 100.0
        )

        name_token_set = (
            fuzz.token_set_ratio(
                s1_name,
                candidate_name
            ) / 100.0
        )

        name_edit_similarity = (
            1 -
            distance.Levenshtein.distance(
                s1_name,
                candidate_name
            )
            /
            max(
                len(s1_name),
                len(candidate_name),
                1
            )
        )

        s1_name_tokens = tokenize(s1_name)
        candidate_name_tokens = tokenize(candidate_name)

        name_token_overlap = (
            len(
                s1_name_tokens &
                candidate_name_tokens
            )
            /
            max(
                len(
                    s1_name_tokens |
                    candidate_name_tokens
                ),
                1
            )
        )

        name_length_diff = abs(
            len(s1_name) -
            len(candidate_name)
        )

        name_token_count_diff = abs(
            len(s1_name_tokens) -
            len(candidate_name_tokens)
        )

        # ADDRESS

        address_ratio = (
            fuzz.ratio(
                s1_address,
                candidate_address
            ) / 100.0
        )

        s1_address_tokens = tokenize(
            s1_address
        )

        candidate_address_tokens = tokenize(
            candidate_address
        )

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

        s1_digits = digit_tokens(
            s1_address
        )

        candidate_digits = digit_tokens(
            candidate_address
        )

        address_digit_overlap = (
            len(
                s1_digits &
                candidate_digits
            )
            /
            max(
                len(
                    s1_digits |
                    candidate_digits
                ),
                1
            )
        )

        address_length_diff = abs(
            len(s1_address) -
            len(candidate_address)
        )

        address_token_count_diff = abs(
            len(s1_address_tokens) -
            len(candidate_address_tokens)
        )

        # COUNTRY

        country_match = int(
            clean_text(row.s1_country)
            ==
            clean_text(row.candidate_country)
            and
            clean_text(row.s1_country) != ""
        )

        # SOURCE

        source_indicator = int(
            str(row.candidate_id).startswith("S3-")
        )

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

    return pd.DataFrame(
        features,
        columns=[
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
    )


print("=" * 60)
print("INFERENCE BENCHMARK")
print("=" * 60)

con = duckdb.connect()

con.execute("SET memory_limit='4GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")
con.execute(
    "SET temp_directory='duckdb_spill_test'"
)

# ------------------------------------------------------------
# TEST TABLES
# ------------------------------------------------------------

for name in ["test_s1", "test_s2", "test_s3"]:
    try:
        con.execute(
            f"DROP TABLE {name}"
        )
    except:
        pass


con.execute(
    """
    CREATE TEMP TABLE test_s1 AS
    SELECT *
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        all_varchar=true
    )
    """,
    [os.path.join(TEST_DIR, "test_source1.tsv")]
)

con.execute(
    """
    CREATE TEMP TABLE test_s2 AS
    SELECT *
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        all_varchar=true
    )
    """,
    [os.path.join(TEST_DIR, "test_source2.tsv")]
)

con.execute(
    """
    CREATE TEMP TABLE test_s3 AS
    SELECT *
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        all_varchar=true
    )
    """,
    [os.path.join(TEST_DIR, "test_source3.tsv")]
)

print("Test tables ready.")


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

model = lgb.Booster(
    model_file=MODEL_FILE
)

print(
    "Model loaded:",
    model.num_feature(),
    "features"
)


# ------------------------------------------------------------
# ONLY 10,000 CANDIDATES
# ------------------------------------------------------------

query = """
SELECT
    c.source1_id,
    c.candidate_id,

    s1.business_name AS s1_name,
    s1.business_address AS s1_address,
    s1.country AS s1_country,

    CASE
        WHEN c.source = 'S2'
        THEN s2.business_name
        ELSE s3.business_name
    END AS candidate_name,

    CASE
        WHEN c.source = 'S2'
        THEN s2.business_address
        ELSE s3.business_address
    END AS candidate_address,

    CASE
        WHEN c.source = 'S2'
        THEN s2.country
        ELSE s3.country
    END AS candidate_country

FROM read_parquet(?) c

JOIN test_s1 s1
    ON c.source1_id = s1.entity_id

LEFT JOIN test_s2 s2
    ON c.source = 'S2'
    AND c.candidate_id = s2.entity_id

LEFT JOIN test_s3 s3
    ON c.source = 'S3'
    AND c.candidate_id = s3.entity_id

LIMIT ?
"""


print()
print("Fetching", BATCH_SIZE, "candidate pairs...")
print()

start = time.time()

df = con.execute(
    query,
    [
        CANDIDATE_FILE,
        BATCH_SIZE
    ]
).fetchdf()

join_time = time.time() - start

print(
    f"JOIN TIME: {join_time:.2f} seconds"
)

print(
    "Rows received:",
    len(df)
)

print()

# ------------------------------------------------------------
# FEATURES
# ------------------------------------------------------------

print("Calculating 15 features...")

start = time.time()

X = calculate_features(df)

feature_time = time.time() - start

print(
    f"FEATURE TIME: {feature_time:.2f} seconds"
)

print(
    "Feature shape:",
    X.shape
)

print()

# ------------------------------------------------------------
# PREDICTION
# ------------------------------------------------------------

print("Running LightGBM...")

start = time.time()

predictions = model.predict(X)

prediction_time = time.time() - start

print(
    f"PREDICTION TIME: {prediction_time:.2f} seconds"
)

print()

print("=" * 60)
print("BENCHMARK COMPLETE")
print("=" * 60)

print(
    f"Join:       {join_time:.2f}s"
)

print(
    f"Features:   {feature_time:.2f}s"
)

print(
    f"Prediction: {prediction_time:.2f}s"
)

print(
    f"Total:      "
    f"{join_time + feature_time + prediction_time:.2f}s"
)

print(
    "Matches >= 0.98:",
    int((predictions >= 0.98).sum())
)

con.close()