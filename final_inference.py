import os
import time

import duckdb
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rapidfuzz import process
from rapidfuzz.fuzz import (
    ratio,
    WRatio,
    token_sort_ratio,
    token_set_ratio,
)
from rapidfuzz.distance import Levenshtein


# ============================================================
# CONFIG
# ============================================================

CANDIDATE_FILE = r"..\candidate_pairs_test_v11.parquet"
TEST_DIR = r"..\dataset\test"
MODEL_FILE = r"..\dataset\train\lightgbm_model.txt"

OUTPUT_DIR = "output"

MATCHES_TEMP = os.path.join(
    OUTPUT_DIR,
    "test_predicted_matches.parquet",
)

MATCHING_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "matching_results.tsv",
)

CANDIDATE_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "candidate_pairs.tsv",
)

THRESHOLD = 0.98

# Keep 100k because your machine has 16 GB RAM.
BATCH_SIZE = 100_000

EXPECTED_CANDIDATE_COUNT = 103_148_430

MEMORY_LIMIT = "4GB"
DUCKDB_THREADS = 2

SPILL_DIR = os.path.abspath("duckdb_spill_fast")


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
# SETUP
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SPILL_DIR, exist_ok=True)

print("=" * 70)
print("FAST FINAL TEST INFERENCE")
print("=" * 70)
print("Candidate file:", CANDIDATE_FILE)
print("Model:", MODEL_FILE)
print("Threshold:", THRESHOLD)
print("Batch size:", f"{BATCH_SIZE:,}")
print()


# ============================================================
# DUCKDB
# ============================================================

con = duckdb.connect()

con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
con.execute(f"SET threads={DUCKDB_THREADS}")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{SPILL_DIR}'")

print("DuckDB configured.")
print()


# ============================================================
# VERIFY CANDIDATE FILE
# ============================================================

print("Verifying candidate file...")

candidate_count = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [CANDIDATE_FILE],
).fetchone()[0]

print(f"Candidate pairs: {candidate_count:,}")

if candidate_count != EXPECTED_CANDIDATE_COUNT:
    print(
        f"WARNING: expected {EXPECTED_CANDIDATE_COUNT:,}, "
        f"found {candidate_count:,}"
    )
else:
    print("Candidate count verified.")

print()


# ============================================================
# TEST FILES
# ============================================================

s1_file = os.path.join(TEST_DIR, "test_source1.tsv")
s2_file = os.path.join(TEST_DIR, "test_source2.tsv")
s3_file = os.path.join(TEST_DIR, "test_source3.tsv")


# ============================================================
# LOAD TEST TABLES
# ============================================================

print("Loading test source tables...")
load_start = time.time()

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
    [s1_file],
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
    [s2_file],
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
    [s3_file],
)

s1_count = con.execute(
    "SELECT COUNT(*) FROM test_s1"
).fetchone()[0]

s2_count = con.execute(
    "SELECT COUNT(*) FROM test_s2"
).fetchone()[0]

s3_count = con.execute(
    "SELECT COUNT(*) FROM test_s3"
).fetchone()[0]

print("S1:", f"{s1_count:,}")
print("S2:", f"{s2_count:,}")
print("S3:", f"{s3_count:,}")
print(f"Load time: {time.time() - load_start:.2f} sec")
print()


# ============================================================
# COMBINED S2/S3 LOOKUP
# ============================================================

print("Creating S2/S3 lookup table...")
combined_start = time.time()

con.execute(
    """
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
    """
)

lookup_count = con.execute(
    "SELECT COUNT(*) FROM test_candidates"
).fetchone()[0]

print("Combined candidates:", f"{lookup_count:,}")
print(f"Lookup time: {time.time() - combined_start:.2f} sec")
print()


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading LightGBM model...")

model = lgb.Booster(model_file=MODEL_FILE)

print("Model features:", model.num_feature())
print("Model feature names:", model.feature_name())

assert model.num_feature() == 15

assert model.feature_name() == FEATURE_NAMES, (
    "\nMODEL FEATURE ORDER MISMATCH\n"
    f"Model:    {model.feature_name()}\n"
    f"Expected: {FEATURE_NAMES}"
)

print("Model feature contract VERIFIED.")
print()


# ============================================================
# DUCKDB FEATURE QUERY
#
# Cheap features are calculated here instead of inside a
# Python loop for every candidate pair.
# ============================================================

FEATURE_QUERY = r"""
WITH cleaned AS (

    SELECT
        c.source1_id,
        c.candidate_id,
        c.source,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(s1.business_name AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS name1,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(tc.business_name AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS name2,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(s1.business_address AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS addr1,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(tc.business_address AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS addr2,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(s1.country AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS country1,

        trim(
            regexp_replace(
                lower(
                    coalesce(
                        CAST(tc.country AS VARCHAR),
                        ''
                    )
                ),
                '\s+',
                ' ',
                'g'
            )
        ) AS country2

    FROM candidate_batch c

    LEFT JOIN test_s1 s1
        ON c.source1_id = s1.entity_id

    LEFT JOIN test_candidates tc
        ON c.candidate_id = tc.entity_id
        AND c.source = tc.source
),

tokens AS (

    SELECT
        *,

        list_distinct(
            regexp_extract_all(
                name1,
                '[a-z0-9]+'
            )
        ) AS name_tokens_1,

        list_distinct(
            regexp_extract_all(
                name2,
                '[a-z0-9]+'
            )
        ) AS name_tokens_2,

        list_distinct(
            regexp_extract_all(
                addr1,
                '[a-z0-9]+'
            )
        ) AS addr_tokens_1,

        list_distinct(
            regexp_extract_all(
                addr2,
                '[a-z0-9]+'
            )
        ) AS addr_tokens_2,

        list_distinct(
            regexp_extract_all(
                addr1,
                '\d+'
            )
        ) AS addr_digits_1,

        list_distinct(
            regexp_extract_all(
                addr2,
                '\d+'
            )
        ) AS addr_digits_2

    FROM cleaned
)

SELECT

    source1_id,
    candidate_id,
    source,

    name1,
    name2,

    addr1,
    addr2,

    CASE
        WHEN
            length(
                list_concat(
                    name_tokens_1,
                    name_tokens_2
                )
            ) = 0
        THEN 0.0

        ELSE
            CAST(
                length(
                    list_intersect(
                        name_tokens_1,
                        name_tokens_2
                    )
                )
                AS DOUBLE
            )
            /
            CAST(
                length(
                    list_distinct(
                        list_concat(
                            name_tokens_1,
                            name_tokens_2
                        )
                    )
                )
                AS DOUBLE
            )
    END AS name_token_overlap,

    abs(
        length(name1) -
        length(name2)
    ) AS name_length_diff,

    abs(
        length(name_tokens_1) -
        length(name_tokens_2)
    ) AS name_token_count_diff,

    CASE
        WHEN
            length(
                list_concat(
                    addr_tokens_1,
                    addr_tokens_2
                )
            ) = 0
        THEN 0.0

        ELSE
            CAST(
                length(
                    list_intersect(
                        addr_tokens_1,
                        addr_tokens_2
                    )
                )
                AS DOUBLE
            )
            /
            CAST(
                length(
                    list_distinct(
                        list_concat(
                            addr_tokens_1,
                            addr_tokens_2
                        )
                    )
                )
                AS DOUBLE
            )
    END AS address_token_overlap,

    CASE
        WHEN
            length(
                list_concat(
                    addr_digits_1,
                    addr_digits_2
                )
            ) = 0
        THEN 0.0

        ELSE
            CAST(
                length(
                    list_intersect(
                        addr_digits_1,
                        addr_digits_2
                    )
                )
                AS DOUBLE
            )
            /
            CAST(
                length(
                    list_distinct(
                        list_concat(
                            addr_digits_1,
                            addr_digits_2
                        )
                    )
                )
                AS DOUBLE
            )
    END AS address_digit_overlap,

    abs(
        length(addr1) -
        length(addr2)
    ) AS address_length_diff,

    abs(
        length(addr_tokens_1) -
        length(addr_tokens_2)
    ) AS address_token_count_diff,

    CAST(
        country1 = country2
        AS INTEGER
    ) AS country_match,

    CASE
        WHEN source = 'S2'
        THEN 2
        ELSE 3
    END AS source_indicator

FROM tokens
"""


# ============================================================
# RAPIDFUZZ PARALLEL PAIRWISE FEATURES
# ============================================================

def pairwise_scores(a, b):

    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)

    name_ratio = (
        process.cpdist(
            a,
            b,
            scorer=ratio,
            workers=-1,
            dtype=np.float64,
        )
        / 100.0
    )

    name_wratio = (
        process.cpdist(
            a,
            b,
            scorer=WRatio,
            workers=-1,
            dtype=np.float64,
        )
        / 100.0
    )

    name_token_sort = (
        process.cpdist(
            a,
            b,
            scorer=token_sort_ratio,
            workers=-1,
            dtype=np.float64,
        )
        / 100.0
    )

    name_token_set = (
        process.cpdist(
            a,
            b,
            scorer=token_set_ratio,
            workers=-1,
            dtype=np.float64,
        )
        / 100.0
    )

    name_edit_similarity = process.cpdist(
        a,
        b,
        scorer=Levenshtein.normalized_similarity,
        workers=-1,
        dtype=np.float64,
    )

    return (
        name_ratio,
        name_wratio,
        name_token_sort,
        name_token_set,
        name_edit_similarity,
    )


# ============================================================
# OPEN CANDIDATE PARQUET
# ============================================================

print("Opening candidate Parquet...")

parquet_file = pq.ParquetFile(
    CANDIDATE_FILE
)

print("Parquet opened.")
print()


# ============================================================
# INFERENCE
# ============================================================

writer = None

total_processed = 0
total_predicted_rows = 0
batch_number = 0

inference_start = time.time()

print("=" * 70)
print("STARTING FAST INFERENCE")
print("=" * 70)
print()


for arrow_batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE
):

    batch_number += 1
    batch_start = time.time()

    batch_count = arrow_batch.num_rows

    if batch_count == 0:
        continue

    # --------------------------------------------------------
    # REGISTER CURRENT 100K CANDIDATES
    # --------------------------------------------------------

    con.register(
        "candidate_batch",
        arrow_batch
    )

    try:

        # ----------------------------------------------------
        # JOIN + CHEAP FEATURES
        #
        # IMPORTANT:
        # to_arrow_table(), NOT arrow_table()
        # ----------------------------------------------------

        joined = con.execute(
            FEATURE_QUERY
        ).to_arrow_table()

    finally:

        con.unregister(
            "candidate_batch"
        )

    # --------------------------------------------------------
    # JOIN VALIDATION
    # --------------------------------------------------------

    if joined.num_rows != batch_count:

        raise RuntimeError(
            f"Batch {batch_number}: "
            f"candidate rows={batch_count:,}, "
            f"joined rows={joined.num_rows:,}"
        )

    # --------------------------------------------------------
    # EXTRACT ARRAYS
    # --------------------------------------------------------

    source1_ids = joined[
        "source1_id"
    ].to_numpy(
        zero_copy_only=False
    )

    candidate_ids = joined[
        "candidate_id"
    ].to_numpy(
        zero_copy_only=False
    )

    names1 = joined[
        "name1"
    ].to_numpy(
        zero_copy_only=False
    )

    names2 = joined[
        "name2"
    ].to_numpy(
        zero_copy_only=False
    )

    # --------------------------------------------------------
    # NAME FUZZY FEATURES
    # --------------------------------------------------------

    (
        name_ratio,
        name_wratio,
        name_token_sort,
        name_token_set,
        name_edit_similarity,
    ) = pairwise_scores(
        names1,
        names2
    )

    # --------------------------------------------------------
    # ADDRESS RATIO
    # --------------------------------------------------------

    addr1 = joined[
        "addr1"
    ].to_numpy(
        zero_copy_only=False
    )

    addr2 = joined[
        "addr2"
    ].to_numpy(
        zero_copy_only=False
    )

    address_ratio = (
        process.cpdist(
            addr1,
            addr2,
            scorer=ratio,
            workers=-1,
            dtype=np.float64,
        )
        / 100.0
    )

    # --------------------------------------------------------
    # CHEAP FEATURE ARRAYS
    # --------------------------------------------------------

    name_token_overlap = joined[
        "name_token_overlap"
    ].to_numpy(
        zero_copy_only=False
    )

    name_length_diff = joined[
        "name_length_diff"
    ].to_numpy(
        zero_copy_only=False
    )

    name_token_count_diff = joined[
        "name_token_count_diff"
    ].to_numpy(
        zero_copy_only=False
    )

    address_token_overlap = joined[
        "address_token_overlap"
    ].to_numpy(
        zero_copy_only=False
    )

    address_digit_overlap = joined[
        "address_digit_overlap"
    ].to_numpy(
        zero_copy_only=False
    )

    address_length_diff = joined[
        "address_length_diff"
    ].to_numpy(
        zero_copy_only=False
    )

    address_token_count_diff = joined[
        "address_token_count_diff"
    ].to_numpy(
        zero_copy_only=False
    )

    country_match = joined[
        "country_match"
    ].to_numpy(
        zero_copy_only=False
    )

    source_indicator = joined[
        "source_indicator"
    ].to_numpy(
        zero_copy_only=False
    )

    # --------------------------------------------------------
    # EXACT 15 FEATURE MATRIX
    # --------------------------------------------------------

    X = np.column_stack(
        [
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
            source_indicator,
        ]
    )

    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    if X.shape != (
        batch_count,
        15
    ):

        raise RuntimeError(
            f"Bad feature shape: {X.shape}; "
            f"expected ({batch_count}, 15)"
        )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    probabilities = model.predict(
        X
    )

    matched_mask = (
        probabilities >= THRESHOLD
    )

    match_source1 = source1_ids[
        matched_mask
    ]

    match_candidate = candidate_ids[
        matched_mask
    ]

    # --------------------------------------------------------
    # WRITE MATCHES
    #
    # NO np.unique(axis=0) HERE.
    #
    # Your NumPy version cannot use axis=0 on object arrays.
    # Final global deduplication happens later in DuckDB.
    # --------------------------------------------------------

    if len(match_source1) > 0:

        pairs = np.column_stack(
            [
                match_source1,
                match_candidate,
            ]
        )

        batch_match_count = len(
            pairs
        )

        match_table = pa.table(
            {
                "source1_id": pairs[
                    :, 0
                ],
                "candidate_id": pairs[
                    :, 1
                ],
            }
        )

        if writer is None:

            writer = pq.ParquetWriter(
                MATCHES_TEMP,
                match_table.schema,
                compression="snappy",
            )

        writer.write_table(
            match_table
        )

    else:

        batch_match_count = 0

    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    total_processed += batch_count
    total_predicted_rows += (
        batch_match_count
    )

    elapsed = (
        time.time()
        - inference_start
    )

    rate = (
        total_processed / elapsed
        if elapsed > 0
        else 0
    )

    remaining = (
        candidate_count
        - total_processed
    )

    eta_minutes = (
        remaining / rate / 60
        if rate > 0
        else 0
    )

    batch_time = (
        time.time()
        - batch_start
    )

    print(
        f"[Batch {batch_number:,}] "
        f"{total_processed:,} / "
        f"{candidate_count:,} "
        f"("
        f"{100 * total_processed / candidate_count:.2f}%"
        f")"
    )

    print(
        f"  Batch rows:     "
        f"{batch_count:,}"
    )

    print(
        f"  Batch matches:  "
        f"{batch_match_count:,}"
    )

    print(
        f"  Batch time:     "
        f"{batch_time:.2f} sec"
    )

    print(
        f"  Overall rate:   "
        f"{rate:,.0f} rows/sec"
    )

    print(
        f"  ETA:            "
        f"{eta_minutes:.1f} min"
    )

    print()


# ============================================================
# CLOSE MATCH WRITER
# ============================================================

if writer is not None:
    writer.close()


print("=" * 70)
print("MODEL INFERENCE COMPLETE")
print("=" * 70)

print(
    f"Processed: "
    f"{total_processed:,}"
)

print(
    f"Predicted rows before final dedup: "
    f"{total_predicted_rows:,}"
)

assert (
    total_processed
    == candidate_count
), (
    f"Processed {total_processed:,} "
    f"but expected {candidate_count:,}"
)

print()


# ============================================================
# CANDIDATE_PAIRS.TSV
# ============================================================

print("=" * 70)
print("CREATING candidate_pairs.tsv")
print("=" * 70)

candidate_query = """
WITH distinct_candidates AS (

    SELECT DISTINCT
        source1_id,
        candidate_id

    FROM read_parquet(?)
),

grouped_candidates AS (

    SELECT
        source1_id,

        string_agg(
            candidate_id,
            ','
            ORDER BY candidate_id
        ) AS candidate_entity_ids

    FROM distinct_candidates

    GROUP BY source1_id
)

SELECT
    s1.entity_id AS source1_entity_id,

    COALESCE(
        g.candidate_entity_ids,
        ''
    ) AS candidate_entity_ids

FROM test_s1 s1

LEFT JOIN grouped_candidates g
    ON s1.entity_id = g.source1_id

ORDER BY s1.entity_id
"""

candidate_output_start = time.time()

con.execute(
    f"""
    COPY (
        {candidate_query}
    )
    TO ?
    WITH (
        FORMAT CSV,
        HEADER TRUE,
        DELIMITER '\t',
        QUOTE '',
        ESCAPE ''
    )
    """,
    [
        CANDIDATE_FILE,
        CANDIDATE_OUTPUT,
    ],
)

print(
    "Created:",
    CANDIDATE_OUTPUT
)

print(
    f"Time: "
    f"{time.time() - candidate_output_start:.2f} sec"
)

print()


# ============================================================
# MATCHING_RESULTS.TSV
# ============================================================

print("=" * 70)
print("CREATING matching_results.tsv")
print("=" * 70)

if os.path.exists(
    MATCHES_TEMP
):

    matching_query = """
    WITH distinct_matches AS (

        SELECT DISTINCT
            source1_id,
            candidate_id

        FROM read_parquet(?)
    ),

    grouped_matches AS (

        SELECT
            source1_id,

            string_agg(
                candidate_id,
                ','
                ORDER BY candidate_id
            ) AS matched_entity_ids

        FROM distinct_matches

        GROUP BY source1_id
    )

    SELECT
        s1.entity_id AS source1_entity_id,

        COALESCE(
            g.matched_entity_ids,
            ''
        ) AS matched_entity_ids

    FROM test_s1 s1

    LEFT JOIN grouped_matches g
        ON s1.entity_id = g.source1_id

    ORDER BY s1.entity_id
    """

    matching_params = [
        MATCHES_TEMP,
        MATCHING_OUTPUT,
    ]

else:

    matching_query = """
    SELECT
        entity_id AS source1_entity_id,
        '' AS matched_entity_ids

    FROM test_s1

    ORDER BY entity_id
    """

    matching_params = [
        MATCHING_OUTPUT,
    ]


matching_output_start = time.time()

con.execute(
    f"""
    COPY (
        {matching_query}
    )
    TO ?
    WITH (
        FORMAT CSV,
        HEADER TRUE,
        DELIMITER '\t',
        QUOTE '',
        ESCAPE ''
    )
    """,
    matching_params,
)

print(
    "Created:",
    MATCHING_OUTPUT
)

print(
    f"Time: "
    f"{time.time() - matching_output_start:.2f} sec"
)

print()


# ============================================================
# FINAL OUTPUT COUNTS
# ============================================================

print("=" * 70)
print("VERIFYING FINAL OUTPUTS")
print("=" * 70)

candidate_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        all_varchar=true
    )
    """,
    [CANDIDATE_OUTPUT],
).fetchone()[0]

matching_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        all_varchar=true
    )
    """,
    [MATCHING_OUTPUT],
).fetchone()[0]

print(
    f"Expected S1 rows: "
    f"{s1_count:,}"
)

print(
    f"Candidate output rows: "
    f"{candidate_rows:,}"
)

print(
    f"Matching output rows: "
    f"{matching_rows:,}"
)

print()


assert candidate_rows == s1_count, (
    f"candidate_pairs.tsv has "
    f"{candidate_rows:,} rows; "
    f"expected {s1_count:,}"
)

assert matching_rows == s1_count, (
    f"matching_results.tsv has "
    f"{matching_rows:,} rows; "
    f"expected {s1_count:,}"
)


# ============================================================
# DONE
# ============================================================

print("=" * 70)
print("OUTPUT COMPLETE")
print("=" * 70)

print(
    "Candidate output:",
    CANDIDATE_OUTPUT
)

print(
    "Matching output:",
    MATCHING_OUTPUT
)

print(
    "Temporary matches:",
    MATCHES_TEMP
)

print("=" * 70)

con.close()

print()
print("Inference pipeline finished.")