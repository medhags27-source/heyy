from pathlib import Path
import time
import re

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from rapidfuzz import fuzz, distance


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent
DATASET = BASE.parent / "dataset"
TEST_DIR = DATASET / "test"

CANDIDATE_FILE = BASE.parent / "candidate_pairs_test_v11.parquet"

S1_FILE = TEST_DIR / "test_source1.tsv"
S2_FILE = TEST_DIR / "test_source2.tsv"
S3_FILE = TEST_DIR / "test_source3.tsv"

TRAIN_FEATURES = DATASET / "train" / "training_features.parquet"

BATCH_SIZE = 100_000


FEATURE_NAMES = [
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
    "source_indicator",
]


# ============================================================
# EXACT TRAINING HELPERS
# ============================================================

def clean_text(value):
    if pd.isna(value):
        return ""

    return re.sub(r"\s+", " ", str(value).lower()).strip()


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


def jaccard(a, b):
    if not a and not b:
        return 0.0

    union = a | b

    if not union:
        return 0.0

    return len(a & b) / len(union)


# ============================================================
# EXACT FEATURE FUNCTION
# ============================================================

def calculate_features(df):

    rows = []

    for row in df.itertuples(index=False):

        s1_name = clean_text(row.s1_business_name)
        candidate_name = clean_text(
            row.candidate_business_name
        )

        s1_address = clean_text(
            row.s1_business_address
        )

        candidate_address = clean_text(
            row.candidate_business_address
        )

        s1_country = clean_text(row.s1_country)
        candidate_country = clean_text(
            row.candidate_country
        )

        name_tokens_1 = tokenize(s1_name)
        name_tokens_2 = tokenize(candidate_name)

        address_tokens_1 = tokenize(s1_address)
        address_tokens_2 = tokenize(candidate_address)

        address_digits_1 = digit_tokens(s1_address)
        address_digits_2 = digit_tokens(
            candidate_address
        )

        max_name_len = max(
            len(s1_name),
            len(candidate_name),
            1,
        )

        name_edit_similarity = (
            1.0
            - distance.Levenshtein.distance(
                s1_name,
                candidate_name,
            )
            / max_name_len
        )

        country_match = int(
            s1_country == candidate_country
        )

        source_indicator = (
            2
            if row.source == "S2"
            else 3
        )

        rows.append([
            fuzz.ratio(
                s1_name,
                candidate_name
            ) / 100.0,

            fuzz.WRatio(
                s1_name,
                candidate_name
            ) / 100.0,

            fuzz.token_sort_ratio(
                s1_name,
                candidate_name
            ) / 100.0,

            fuzz.token_set_ratio(
                s1_name,
                candidate_name
            ) / 100.0,

            name_edit_similarity,

            jaccard(
                name_tokens_1,
                name_tokens_2
            ),

            abs(
                len(s1_name)
                - len(candidate_name)
            ),

            abs(
                len(name_tokens_1)
                - len(name_tokens_2)
            ),

            fuzz.ratio(
                s1_address,
                candidate_address
            ) / 100.0,

            jaccard(
                address_tokens_1,
                address_tokens_2
            ),

            jaccard(
                address_digits_1,
                address_digits_2
            ),

            abs(
                len(s1_address)
                - len(candidate_address)
            ),

            abs(
                len(address_tokens_1)
                - len(address_tokens_2)
            ),

            country_match,

            source_indicator,
        ])

    return pd.DataFrame(
        rows,
        columns=FEATURE_NAMES,
    )


# ============================================================
# LOAD FIRST 100K CANDIDATES
# ============================================================

print("=" * 80)
print("INFERENCE PREFLIGHT")
print("=" * 80)

pf = pq.ParquetFile(CANDIDATE_FILE)

batch = next(
    pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[
            "source1_id",
            "candidate_id",
            "source",
        ],
    )
)

candidate_df = batch.to_pandas()

print(
    f"Candidate rows: {len(candidate_df):,}"
)

print()


# ============================================================
# DUCKDB JOIN
# ============================================================

print("=" * 80)
print("LOADING + JOINING")
print("=" * 80)

con = duckdb.connect()

con.execute(
    "PRAGMA memory_limit='4GB'"
)

con.execute(
    "PRAGMA threads=2"
)

con.execute(
    "PRAGMA preserve_insertion_order=false"
)

con.execute(f"""
    CREATE TEMP TABLE test_s1 AS
    SELECT
        entity_id,
        business_name,
        business_address,
        country
    FROM read_csv_auto(
        '{S1_FILE.as_posix()}',
        delim='\\t',
        header=true,
        all_varchar=true
    )
""")

con.execute(f"""
    CREATE TEMP TABLE test_s2 AS
    SELECT
        entity_id,
        business_name,
        business_address,
        country
    FROM read_csv_auto(
        '{S2_FILE.as_posix()}',
        delim='\\t',
        header=true,
        all_varchar=true
    )
""")

con.execute(f"""
    CREATE TEMP TABLE test_s3 AS
    SELECT
        entity_id,
        business_name,
        business_address,
        country
    FROM read_csv_auto(
        '{S3_FILE.as_posix()}',
        delim='\\t',
        header=true,
        all_varchar=true
    )
""")

con.execute("""
    CREATE TEMP TABLE test_candidates AS

    SELECT
        entity_id,
        business_name,
        business_address,
        country,
        'S2' AS source
    FROM test_s2

    UNION ALL

    SELECT
        entity_id,
        business_name,
        business_address,
        country,
        'S3' AS source
    FROM test_s3
""")

con.register(
    "candidate_batch",
    candidate_df
)

join_start = time.perf_counter()

joined_df = con.execute("""
    SELECT
        c.source1_id,
        c.candidate_id,
        c.source,

        s1.business_name AS s1_business_name,
        s1.business_address AS s1_business_address,
        s1.country AS s1_country,

        candidate.business_name
            AS candidate_business_name,

        candidate.business_address
            AS candidate_business_address,

        candidate.country
            AS candidate_country

    FROM candidate_batch c

    LEFT JOIN test_s1 s1
        ON c.source1_id = s1.entity_id

    LEFT JOIN test_candidates candidate
        ON c.candidate_id = candidate.entity_id
        AND c.source = candidate.source
""").fetchdf()

join_time = time.perf_counter() - join_start

print(
    f"Join time: {join_time:.3f} sec"
)

print(
    f"Joined rows: {len(joined_df):,}"
)

print()


# ============================================================
# FEATURE BENCHMARK
# ============================================================

print("=" * 80)
print("BENCHMARKING EXACT FEATURE CALCULATION")
print("=" * 80)

feature_start = time.perf_counter()

X = calculate_features(joined_df)

feature_time = time.perf_counter() - feature_start

feature_rate = (
    len(joined_df) / feature_time
    if feature_time > 0
    else 0
)

print(
    f"Feature calculation time : "
    f"{feature_time:.3f} sec"
)

print(
    f"Feature throughput       : "
    f"{feature_rate:,.0f} rows/sec"
)

print()


# ============================================================
# ETA
# ============================================================

TOTAL = 103_148_430

eta_seconds = (
    TOTAL / feature_rate
    if feature_rate > 0
    else float("inf")
)

eta_hours = eta_seconds / 3600

print("=" * 80)
print("PROJECTED FEATURE-CALCULATION ETA")
print("=" * 80)

print(
    f"Total candidate rows : {TOTAL:,}"
)

print(
    f"Measured rate        : "
    f"{feature_rate:,.0f} rows/sec"
)

print(
    f"Projected ETA        : "
    f"{eta_hours:.2f} hours"
)

print()


# ============================================================
# FEATURE SANITY
# ============================================================

print("=" * 80)
print("FEATURE SANITY")
print("=" * 80)

print(
    f"Feature shape: {X.shape}"
)

print(
    f"Feature columns: {list(X.columns)}"
)

print()

print(
    X.head(3).to_string(index=False)
)

print()


# ============================================================
# TRAINING FEATURE ARTIFACT INSPECTION
# ============================================================

print("=" * 80)
print("INSPECTING TRAINING FEATURES")
print("=" * 80)

if not TRAIN_FEATURES.exists():

    print(
        "⚠️ training_features.parquet not found:"
    )

    print(TRAIN_FEATURES)

else:

    train_pf = pq.ParquetFile(
        TRAIN_FEATURES
    )

    print(
        f"Training rows: "
        f"{train_pf.metadata.num_rows:,}"
    )

    print(
        "Training columns:"
    )

    print(
        train_pf.schema_arrow.names
    )

    print()

    train_sample = next(
        train_pf.iter_batches(
            batch_size=10,
        )
    ).to_pandas()

    print("First 10 training rows:")
    print(
        train_sample.to_string(
            index=False
        )
    )

print()


# ============================================================
# DONE
# ============================================================

print("=" * 80)
print("PREFLIGHT COMPLETE")
print("=" * 80)

print()
print(
    "DO NOT START FULL INFERENCE YET."
)

print(
    "Send me:"
)

print(
    "1. Feature throughput"
)

print(
    "2. Projected ETA"
)

print(
    "3. Training feature column list"
)

print(
    "4. First 10 training rows"
)