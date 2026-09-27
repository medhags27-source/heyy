import os
import time
import duckdb


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CANDIDATE_FILE = os.path.abspath(
    os.path.join(BASE_DIR, "..", "candidate_pairs_test_v11.parquet")
)

TEST_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..", "dataset", "test")
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")

MATCHES_TEMP = os.path.join(
    OUTPUT_DIR,
    "test_predicted_matches.parquet"
)

CANDIDATE_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "candidate_pairs.tsv"
)

MATCHING_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "matching_results.tsv"
)


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("FINAL SUBMISSION FINALIZATION")
print("=" * 70)

print("\nChecking files...")

if not os.path.exists(CANDIDATE_FILE):
    raise FileNotFoundError(
        f"Candidate parquet not found:\n{CANDIDATE_FILE}"
    )

if not os.path.exists(MATCHES_TEMP):
    raise FileNotFoundError(
        f"Predicted matches parquet not found:\n{MATCHES_TEMP}\n\n"
        "DO NOT rerun blindly — this file should have been created "
        "by the completed inference."
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Candidate parquet :", CANDIDATE_FILE)
print("Predicted matches :", MATCHES_TEMP)
print()


# ============================================================
# DUCKDB
# ============================================================

con = duckdb.connect()

# Use available memory sensibly.
con.execute("SET memory_limit='12GB'")
con.execute("SET threads=8")

print("DuckDB ready.")


# ============================================================
# LOAD TEST SOURCE 1
# ============================================================

S1_FILE = os.path.join(TEST_DIR, "test_source1.tsv")

if not os.path.exists(S1_FILE):
    raise FileNotFoundError(S1_FILE)

print("\nLoading test Source 1...")

con.execute("""
    CREATE OR REPLACE TABLE test_s1 AS
    SELECT *
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        auto_detect=true
    )
""", [S1_FILE])

s1_count = con.execute(
    "SELECT COUNT(*) FROM test_s1"
).fetchone()[0]

print(f"Source 1 rows: {s1_count:,}")


# ============================================================
# CREATE CANDIDATE_PAIRS.TSV
# ============================================================

print("\n" + "=" * 70)
print("CREATING candidate_pairs.tsv")
print("=" * 70)

candidate_start = time.time()

candidate_path_sql = (
    CANDIDATE_FILE
    .replace("\\", "/")
    .replace("'", "''")
)

candidate_query = f"""
WITH distinct_candidates AS (

    SELECT DISTINCT
        source1_id,
        candidate_id

    FROM read_parquet('{candidate_path_sql}')
),

grouped_candidates AS (

    SELECT
        source1_id,

        string_agg(
            CAST(candidate_id AS VARCHAR),
            ','
            ORDER BY CAST(candidate_id AS VARCHAR)
        ) AS candidate_entity_ids

    FROM distinct_candidates

    GROUP BY source1_id
)

SELECT
    CAST(s.entity_id AS VARCHAR) AS source1_entity_id,

    COALESCE(
        g.candidate_entity_ids,
        ''
    ) AS candidate_entity_ids

FROM test_s1 s

LEFT JOIN grouped_candidates g
    ON CAST(s.entity_id AS VARCHAR)
       =
       CAST(g.source1_id AS VARCHAR)

ORDER BY CAST(s.entity_id AS VARCHAR)
"""

con.execute(
    """
    COPY (
        SELECT *
        FROM (
    """ + candidate_query + """
        )
    )
    TO ?
    WITH (
        FORMAT CSV,
        HEADER TRUE,
        DELIMITER '\t'
    )
    """,
    [CANDIDATE_OUTPUT]
)

candidate_time = time.time() - candidate_start

print(f"\nCreated:")
print(CANDIDATE_OUTPUT)
print(f"Time: {candidate_time / 60:.2f} min")


# ============================================================
# VERIFY CANDIDATE OUTPUT
# ============================================================

print("\nVerifying candidate_pairs.tsv...")

candidate_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        auto_detect=true
    )
    """,
    [CANDIDATE_OUTPUT]
).fetchone()[0]

print(f"Candidate output rows: {candidate_rows:,}")

if candidate_rows != s1_count:
    raise RuntimeError(
        f"BAD ROW COUNT: expected {s1_count:,}, "
        f"got {candidate_rows:,}"
    )

print("Candidate row count OK.")


# ============================================================
# CREATE MATCHING_RESULTS.TSV
# ============================================================

print("\n" + "=" * 70)
print("CREATING matching_results.tsv")
print("=" * 70)

matching_start = time.time()

matches_path_sql = (
    MATCHES_TEMP
    .replace("\\", "/")
    .replace("'", "''")
)

matching_query = f"""
WITH distinct_matches AS (

    SELECT DISTINCT
        source1_id,
        candidate_id

    FROM read_parquet('{matches_path_sql}')
),

grouped_matches AS (

    SELECT
        source1_id,

        string_agg(
            CAST(candidate_id AS VARCHAR),
            ','
            ORDER BY CAST(candidate_id AS VARCHAR)
        ) AS matched_entity_ids

    FROM distinct_matches

    GROUP BY source1_id
)

SELECT
    CAST(s.entity_id AS VARCHAR) AS source1_entity_id,

    COALESCE(
        g.matched_entity_ids,
        ''
    ) AS matched_entity_ids

FROM test_s1 s

LEFT JOIN grouped_matches g
    ON CAST(s.entity_id AS VARCHAR)
       =
       CAST(g.source1_id AS VARCHAR)

ORDER BY CAST(s.entity_id AS VARCHAR)
"""

con.execute(
    """
    COPY (
        SELECT *
        FROM (
    """ + matching_query + """
        )
    )
    TO ?
    WITH (
        FORMAT CSV,
        HEADER TRUE,
        DELIMITER '\t'
    )
    """,
    [MATCHING_OUTPUT]
)

matching_time = time.time() - matching_start

print("\nCreated:")
print(MATCHING_OUTPUT)
print(f"Time: {matching_time / 60:.2f} min")


# ============================================================
# VERIFY MATCHING OUTPUT
# ============================================================

print("\nVerifying matching_results.tsv...")

matching_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM read_csv(
        ?,
        delim='\t',
        header=true,
        auto_detect=true
    )
    """,
    [MATCHING_OUTPUT]
).fetchone()[0]

print(f"Matching output rows: {matching_rows:,}")

if matching_rows != s1_count:
    raise RuntimeError(
        f"BAD ROW COUNT: expected {s1_count:,}, "
        f"got {matching_rows:,}"
    )

print("Matching row count OK.")


# ============================================================
# SHOW OUTPUT SIZES
# ============================================================

print("\n" + "=" * 70)
print("FINAL OUTPUTS")
print("=" * 70)

for path in [CANDIDATE_OUTPUT, MATCHING_OUTPUT]:

    size_mb = os.path.getsize(path) / (1024 * 1024)

    print(
        f"{os.path.basename(path):30s}"
        f"{size_mb:10.1f} MB"
    )


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 70)
print("FINALIZATION COMPLETE")
print("=" * 70)

print("\nFiles:")
print(f"1. {MATCHING_OUTPUT}")
print(f"2. {CANDIDATE_OUTPUT}")

print("\nNext step:")
print(
    r"python utils\validate_submission.py "
    r"--matching output\matching_results.tsv "
    r"--candidate output\candidate_pairs.tsv "
    r"--test-dir ..\dataset\test"
)

con.close()