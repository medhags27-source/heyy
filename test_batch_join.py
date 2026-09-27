from pathlib import Path
import time

import duckdb
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# CONFIG
# ============================================================

BASE = Path(__file__).resolve().parent
DATASET = BASE.parent / "dataset"

CANDIDATE_FILE = BASE.parent / "candidate_pairs_test_v11.parquet"

S1_FILE = DATASET / "test" / "test_source1.tsv"
S2_FILE = DATASET / "test" / "test_source2.tsv"
S3_FILE = DATASET / "test" / "test_source3.tsv"

# IMPORTANT: 100K diagnostic
BATCH_SIZE = 100_000

DB_MEMORY = "4GB"
DB_THREADS = 2


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("100K BATCH JOIN DIAGNOSTIC")
print("=" * 70)

print(f"Candidate file : {CANDIDATE_FILE}")
print(f"S1             : {S1_FILE}")
print(f"S2             : {S2_FILE}")
print(f"S3             : {S3_FILE}")
print(f"Batch size     : {BATCH_SIZE:,}")
print()


# ============================================================
# FILE CHECKS
# ============================================================

for path in [
    CANDIDATE_FILE,
    S1_FILE,
    S2_FILE,
    S3_FILE,
]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")


# ============================================================
# READ FIRST 100K CANDIDATES
# ============================================================

print("Reading first 100K candidate rows...")

candidate_pf = pq.ParquetFile(CANDIDATE_FILE)

batch_reader = candidate_pf.iter_batches(
    batch_size=BATCH_SIZE,
    columns=[
        "source1_id",
        "candidate_id",
        "source",
    ],
)

first_batch = next(batch_reader)

candidate_df = first_batch.to_pandas()

print(f"Candidate rows loaded: {len(candidate_df):,}")
print()

print("Candidate columns:")
print(candidate_df.columns.tolist())
print()

print("First 5 candidate rows:")
print(candidate_df.head())
print()


# ============================================================
# DUCKDB SETUP
# ============================================================

print("=" * 70)
print("SETTING UP DUCKDB")
print("=" * 70)

con = duckdb.connect()

con.execute(f"PRAGMA memory_limit='{DB_MEMORY}'")
con.execute(f"PRAGMA threads={DB_THREADS}")
con.execute("PRAGMA preserve_insertion_order=false")

spill_dir = BASE / "duckdb_spill"
spill_dir.mkdir(exist_ok=True)

con.execute(
    f"PRAGMA temp_directory='{spill_dir.as_posix()}'"
)

print(f"Memory limit : {DB_MEMORY}")
print(f"Threads      : {DB_THREADS}")
print(f"Spill dir    : {spill_dir}")
print()


# ============================================================
# LOAD S1
# ============================================================

print("=" * 70)
print("LOADING TEST SOURCE 1")
print("=" * 70)

start = time.perf_counter()

con.execute(f"""
    CREATE OR REPLACE TEMP TABLE test_s1 AS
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

s1_count = con.execute(
    "SELECT COUNT(*) FROM test_s1"
).fetchone()[0]

print(f"S1 rows: {s1_count:,}")
print(f"Load time: {time.perf_counter() - start:.2f} sec")
print()


# ============================================================
# LOAD S2
# ============================================================

print("=" * 70)
print("LOADING TEST SOURCE 2")
print("=" * 70)

start = time.perf_counter()

con.execute(f"""
    CREATE OR REPLACE TEMP TABLE test_s2 AS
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

s2_count = con.execute(
    "SELECT COUNT(*) FROM test_s2"
).fetchone()[0]

print(f"S2 rows: {s2_count:,}")
print(f"Load time: {time.perf_counter() - start:.2f} sec")
print()


# ============================================================
# LOAD S3
# ============================================================

print("=" * 70)
print("LOADING TEST SOURCE 3")
print("=" * 70)

start = time.perf_counter()

con.execute(f"""
    CREATE OR REPLACE TEMP TABLE test_s3 AS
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

s3_count = con.execute(
    "SELECT COUNT(*) FROM test_s3"
).fetchone()[0]

print(f"S3 rows: {s3_count:,}")
print(f"Load time: {time.perf_counter() - start:.2f} sec")
print()


# ============================================================
# REGISTER CANDIDATE BATCH
# ============================================================

print("=" * 70)
print("REGISTERING 100K CANDIDATE BATCH")
print("=" * 70)

con.register("candidate_batch", candidate_df)

print(
    f"Input rows             : {len(candidate_df):,}"
)

print(
    f"Distinct source1 IDs   : "
    f"{candidate_df['source1_id'].nunique():,}"
)

print(
    f"Distinct candidate IDs : "
    f"{candidate_df['candidate_id'].nunique():,}"
)

print(
    f"Duplicate candidate rows: "
    f"{len(candidate_df) - len(candidate_df.drop_duplicates()):,}"
)

print()


# ============================================================
# 100K JOIN
# ============================================================

print("=" * 70)
print("STARTING 100K LEFT JOIN")
print("=" * 70)

join_start = time.perf_counter()

query = """
SELECT
    c.source1_id,
    c.candidate_id,
    c.source,

    s1.business_name AS s1_business_name,
    s1.business_address AS s1_business_address,
    s1.country AS s1_country,

    candidate.business_name AS candidate_business_name,
    candidate.business_address AS candidate_business_address,
    candidate.country AS candidate_country

FROM candidate_batch c

LEFT JOIN test_s1 s1
    ON c.source1_id = s1.entity_id

LEFT JOIN (
    SELECT
        entity_id,
        business_name,
        business_address,
        country
    FROM test_s2

    UNION ALL

    SELECT
        entity_id,
        business_name,
        business_address,
        country
    FROM test_s3
) candidate
    ON c.candidate_id = candidate.entity_id
"""

result_df = con.execute(query).fetchdf()

join_time = time.perf_counter() - join_start


# ============================================================
# JOIN RESULTS
# ============================================================

print()
print("=" * 70)
print("JOIN COMPLETE")
print("=" * 70)

print(f"Input candidate rows : {len(candidate_df):,}")
print(f"Output joined rows   : {len(result_df):,}")
print(f"Join time             : {join_time:.2f} sec")

if join_time > 0:
    throughput = len(candidate_df) / join_time

    print(
        f"Throughput            : "
        f"{throughput:,.0f} candidate rows/sec"
    )

print()


# ============================================================
# REAL SANITY CHECKS
# ============================================================

print("=" * 70)
print("SANITY CHECKS")
print("=" * 70)

missing_s1 = result_df["s1_business_name"].isna().sum()

missing_candidate = (
    result_df["candidate_business_name"].isna().sum()
)

print(
    f"Missing S1 joins        : {missing_s1:,}"
)

print(
    f"Missing candidate joins : {missing_candidate:,}"
)

print()

# With LEFT JOIN, this should match exactly.
rows_preserved = len(result_df) == len(candidate_df)

print(
    f"Input rows == output rows: "
    f"{rows_preserved}"
)

print()


# ============================================================
# SOURCE DISTRIBUTION
# ============================================================

print("Source distribution:")

print(
    result_df["source"].value_counts(dropna=False)
)

print()


# ============================================================
# NULL DETAILS
# ============================================================

if missing_s1 > 0:
    print("⚠️ WARNING: Some source1 IDs were not found.")

    missing_s1_ids = (
        result_df.loc[
            result_df["s1_business_name"].isna(),
            "source1_id"
        ]
        .drop_duplicates()
        .head(20)
        .tolist()
    )

    print("Example missing S1 IDs:")
    print(missing_s1_ids)
    print()

if missing_candidate > 0:
    print(
        "⚠️ WARNING: Some candidate IDs were not found "
        "in S2/S3."
    )

    missing_candidate_ids = (
        result_df.loc[
            result_df["candidate_business_name"].isna(),
            "candidate_id"
        ]
        .drop_duplicates()
        .head(20)
        .tolist()
    )

    print("Example missing candidate IDs:")
    print(missing_candidate_ids)
    print()


# ============================================================
# FINAL STATUS
# ============================================================

print("=" * 70)

if (
    rows_preserved
    and missing_s1 == 0
    and missing_candidate == 0
):
    print("✅ DIAGNOSTIC PASSED")
    print("All 100K candidate rows survived the joins.")
else:
    print("⚠️ DIAGNOSTIC FOUND AN ISSUE")
    print("Do NOT start full inference yet.")

print("=" * 70)

print()
print(f"JOIN TIME       : {join_time:.2f} sec")

if join_time > 0:
    print(
        f"THROUGHPUT      : "
        f"{len(candidate_df) / join_time:,.0f} rows/sec"
    )

print()
print("Done.")