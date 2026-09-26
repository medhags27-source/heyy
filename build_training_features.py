import re
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rapidfuzz.fuzz import (
    ratio,
    WRatio,
    token_sort_ratio,
    token_set_ratio
)

from rapidfuzz.distance import Levenshtein


# ============================================================
# CONFIG
# ============================================================

DB_PATH = "dataset/train/candidate_work.duckdb"

CANDIDATE_FILE = "dataset/train/v11_candidates.parquet"

OUTPUT_FILE = "dataset/train/training_features.parquet"

BATCH_SIZE = 50_000


# ============================================================
# CONNECT TO DUCKDB
# ============================================================

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='4GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")


# ============================================================
# CHECK CANDIDATE FILE
# ============================================================

candidate_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{CANDIDATE_FILE}')
""").fetchone()[0]

print(
    f"Total V11 candidate pairs: {candidate_count:,}"
)


# ============================================================
# GROUND TRUTH LOOKUP
# ============================================================

print("Building ground-truth lookup...")

con.execute("""
    CREATE OR REPLACE TEMP TABLE gt_pairs AS

    SELECT DISTINCT
        source1_entity_id AS source1_id,
        TRIM(candidate_id) AS candidate_id

    FROM ground_truth,

    UNNEST(
        STRING_SPLIT(
            matched_entity_ids,
            ','
        )
    ) AS t(candidate_id)

    WHERE matched_entity_ids IS NOT NULL
      AND matched_entity_ids <> ''
""")


gt_count = con.execute("""
    SELECT COUNT(*)
    FROM gt_pairs
""").fetchone()[0]


print(
    f"Ground-truth positive pairs: {gt_count:,}"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean(value):

    if pd.isna(value):
        return ""

    return str(value).lower().strip()


def tokens(value):

    return set(
        re.findall(
            r"[a-z0-9]+",
            clean(value)
        )
    )


def token_overlap(a, b):

    ta = tokens(a)
    tb = tokens(b)

    if not ta or not tb:
        return 0.0

    return len(ta & tb) / len(ta | tb)


def digit_tokens(value):

    return set(
        re.findall(
            r"\d+",
            clean(value)
        )
    )


def digit_overlap(a, b):

    da = digit_tokens(a)
    db = digit_tokens(b)

    if not da or not db:
        return 0.0

    return len(da & db) / len(da | db)


def edit_similarity(a, b):

    a = clean(a)
    b = clean(b)

    if not a and not b:
        return 1.0

    if not a or not b:
        return 0.0

    distance = Levenshtein.distance(
        a,
        b
    )

    return 1.0 - (
        distance /
        max(len(a), len(b))
    )


# ============================================================
# 15 FEATURES
# ============================================================

feature_names = [

    # NAME
    "name_ratio",
    "name_wratio",
    "name_token_sort",
    "name_token_set",
    "name_edit_similarity",
    "name_token_overlap",
    "name_length_diff",
    "name_token_count_diff",

    # ADDRESS
    "address_ratio",
    "address_token_overlap",
    "address_digit_overlap",
    "address_length_diff",
    "address_token_count_diff",

    # COUNTRY
    "country_match",

    # SOURCE
    "source_indicator"
]


# ============================================================
# FEATURE GENERATION
# ============================================================

def build_features(df):

    features = []

    for row in df.itertuples(index=False):

        name1 = clean(row.s1_name)
        name2 = clean(row.candidate_name)

        addr1 = clean(row.s1_address)
        addr2 = clean(row.candidate_address)

        country1 = clean(row.s1_country)
        country2 = clean(row.candidate_country)

        name_tokens_1 = tokens(name1)
        name_tokens_2 = tokens(name2)

        address_tokens_1 = tokens(addr1)
        address_tokens_2 = tokens(addr2)

        # ----------------------------------------------------
        # NAME FEATURES
        # ----------------------------------------------------

        name_ratio = (
            ratio(name1, name2) / 100.0
        )

        name_wratio = (
            WRatio(name1, name2) / 100.0
        )

        name_token_sort = (
            token_sort_ratio(
                name1,
                name2
            ) / 100.0
        )

        name_token_set = (
            token_set_ratio(
                name1,
                name2
            ) / 100.0
        )

        name_edit = edit_similarity(
            name1,
            name2
        )

        name_overlap = token_overlap(
            name1,
            name2
        )

        name_length_diff = abs(
            len(name1) -
            len(name2)
        )

        name_token_count_diff = abs(
            len(name_tokens_1) -
            len(name_tokens_2)
        )

        # ----------------------------------------------------
        # ADDRESS FEATURES
        # ----------------------------------------------------

        address_ratio = (
            ratio(
                addr1,
                addr2
            ) / 100.0
        )

        address_overlap = token_overlap(
            addr1,
            addr2
        )

        address_digit_overlap = digit_overlap(
            addr1,
            addr2
        )

        address_length_diff = abs(
            len(addr1) -
            len(addr2)
        )

        address_token_count_diff = abs(
            len(address_tokens_1) -
            len(address_tokens_2)
        )

        # ----------------------------------------------------
        # COUNTRY
        # ----------------------------------------------------

        country_match = int(
            country1 == country2
            and country1 != ""
        )

        # ----------------------------------------------------
        # SOURCE
        # ----------------------------------------------------

        source_indicator = int(
            str(row.candidate_id).startswith("S3-")
        )

        # ----------------------------------------------------
        # APPEND 15 FEATURES
        # ----------------------------------------------------

        features.append([

            name_ratio,
            name_wratio,
            name_token_sort,
            name_token_set,
            name_edit,
            name_overlap,
            name_length_diff,
            name_token_count_diff,

            address_ratio,
            address_overlap,
            address_digit_overlap,
            address_length_diff,
            address_token_count_diff,

            country_match,

            source_indicator
        ])

    return pd.DataFrame(
        features,
        columns=feature_names
    )


# ============================================================
# STREAM CANDIDATES FROM DUCKDB
# ============================================================

print()
print("Starting feature generation...")
print(
    f"Batch size: {BATCH_SIZE:,}"
)


query = f"""
WITH candidates AS (

    SELECT
        source1_id,
        candidate_id

    FROM read_parquet(
        '{CANDIDATE_FILE}'
    )
),

s2_pairs AS (

    SELECT

        c.source1_id,
        c.candidate_id,

        s1.name_normalized
            AS s1_name,

        s1.business_address
            AS s1_address,

        s1.country
            AS s1_country,

        s2.name_normalized
            AS candidate_name,

        s2.business_address
            AS candidate_address,

        s2.country
            AS candidate_country,

        CASE
            WHEN g.source1_id IS NOT NULL
            THEN 1
            ELSE 0
        END AS label

    FROM candidates c

    JOIN s1
        ON c.source1_id =
           s1.entity_id

    JOIN s2
        ON c.candidate_id =
           s2.entity_id

    LEFT JOIN gt_pairs g
        ON c.source1_id =
           g.source1_id

       AND c.candidate_id =
           g.candidate_id

    WHERE c.candidate_id
          LIKE 'S2-%'
),

s3_pairs AS (

    SELECT

        c.source1_id,
        c.candidate_id,

        s1.name_normalized
            AS s1_name,

        s1.business_address
            AS s1_address,

        s1.country
            AS s1_country,

        s3.name_normalized
            AS candidate_name,

        s3.business_address
            AS candidate_address,

        s3.country
            AS candidate_country,

        CASE
            WHEN g.source1_id IS NOT NULL
            THEN 1
            ELSE 0
        END AS label

    FROM candidates c

    JOIN s1
        ON c.source1_id =
           s1.entity_id

    JOIN s3
        ON c.candidate_id =
           s3.entity_id

    LEFT JOIN gt_pairs g
        ON c.source1_id =
           g.source1_id

       AND c.candidate_id =
           g.candidate_id

    WHERE c.candidate_id
          LIKE 'S3-%'
)

SELECT *
FROM s2_pairs

UNION ALL

SELECT *
FROM s3_pairs
"""


reader = con.execute(
    query
).fetch_record_batch(
    rows_per_batch=BATCH_SIZE
)


# ============================================================
# PARQUET WRITER
# ============================================================

writer = None

total_processed = 0
total_positive = 0


# ============================================================
# PROCESS BATCHES
# ============================================================

for arrow_batch in reader:

    df = arrow_batch.to_pandas()

    batch_count = len(df)

    print()
    print(
        "Processing:",
        f"{total_processed:,}",
        "->",
        f"{total_processed + batch_count:,}"
    )

    # --------------------------------------------------------
    # BUILD 15 FEATURES
    # --------------------------------------------------------

    feature_df = build_features(df)

    # --------------------------------------------------------
    # ADD IDS
    # --------------------------------------------------------

    result = pd.DataFrame({

        "source1_id":
            df["source1_id"].values,

        "candidate_id":
            df["candidate_id"].values

    })

    result = pd.concat(
        [
            result,
            feature_df
        ],
        axis=1
    )

    # --------------------------------------------------------
    # LABEL
    # --------------------------------------------------------

    result["label"] = (
        df["label"]
        .astype(np.int8)
        .values
    )

    # --------------------------------------------------------
    # WRITE PARQUET
    # --------------------------------------------------------

    table = pa.Table.from_pandas(
        result,
        preserve_index=False
    )

    if writer is None:

        writer = pq.ParquetWriter(
            OUTPUT_FILE,
            table.schema,
            compression="snappy"
        )

    writer.write_table(table)

    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    total_processed += batch_count

    total_positive += int(
        result["label"].sum()
    )

    print(
        f"Processed: "
        f"{total_processed:,} / "
        f"{candidate_count:,}"
    )

    print(
        f"Positive labels so far: "
        f"{total_positive:,}"
    )


# ============================================================
# CLOSE
# ============================================================

if writer is not None:
    writer.close()


con.close()


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("========================================")
print("FEATURE GENERATION COMPLETE")
print("========================================")

print(
    f"Total candidate pairs: "
    f"{total_processed:,}"
)

print(
    f"Positive labels: "
    f"{total_positive:,}"
)

print(
    f"Negative labels: "
    f"{total_processed - total_positive:,}"
)

print(
    f"Feature columns: "
    f"{len(feature_names)}"
)

print()
print("Features:")

for i, name in enumerate(
    feature_names,
    start=1
):

    print(
        f"{i}. {name}"
    )

print()
print(
    "Output:",
    OUTPUT_FILE
)

print("========================================")