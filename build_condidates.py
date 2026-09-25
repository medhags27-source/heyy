import duckdb
from pathlib import Path

# ============================================================
# MEMORY-SAFE CANDIDATE GENERATION - VERSION 2
# ============================================================

BASE = Path("dataset/train")

S1 = BASE / "train_source1.tsv"
S2 = BASE / "train_source2.tsv"
S3 = BASE / "train_source3.tsv"
GT = BASE / "train_ground_truth.tsv"

OUTPUT = BASE / "candidate_pairs_train.parquet"
DB_PATH = BASE / "candidate_work.duckdb"
TMP_DIR = BASE / "duckdb_tmp"

TMP_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("MEMORY-SAFE BUSINESS ENTITY CANDIDATE GENERATION V2")
print("=" * 60)

# ------------------------------------------------------------
# DuckDB configuration
# ------------------------------------------------------------

con = duckdb.connect(str(DB_PATH))

con.execute("SET memory_limit='4GB'")
con.execute("SET threads=2")
con.execute(
    f"SET temp_directory='{TMP_DIR.resolve().as_posix()}'"
)
con.execute("SET preserve_insertion_order=false")

print("\nDuckDB configured:")
print("  RAM limit : 4 GB")
print("  Threads   : 2")
print("  Temp disk : duckdb_tmp/")


def sql_path(path):
    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace("'", "''")
    )


# ============================================================
# NORMALIZATION
# ============================================================

NORMALIZE = r"""
regexp_replace(
    regexp_replace(
        lower(coalesce(business_name, '')),
        '[^\p{L}\p{N}]+',
        ' ',
        'g'
    ),
    '[[:space:]]+',
    ' ',
    'g'
)
"""


# ============================================================
# COMMON WORDS
# ============================================================

COMMON_WORDS = [
    "inc",
    "llc",
    "ltd",
    "limited",
    "corp",
    "corporation",
    "company",
    "co",
    "plc",
    "pvt",
    "private",
    "group",
    "holdings",
    "services",
    "service",
    "solutions",
    "international",
    "the",
    "and",
    "for",
    "shop",
    "store",
    "restaurant",
    "restaurants",
    "hotel",
    "clinic",
    "center",
    "centre",
    "school",
    "college",
    "hospital",
    "market",
    "mart",
]

COMMON_SQL = ", ".join(
    "'" + word.replace("'", "''") + "'"
    for word in COMMON_WORDS
)


# ============================================================
# 1. LOAD SOURCE 1
# ============================================================

print("\n[1/8] Loading Source 1...")

con.execute(f"""
CREATE OR REPLACE TABLE s1 AS
SELECT
    entity_id,
    business_name,
    business_address,
    country,
    trim({NORMALIZE}) AS name_normalized
FROM read_csv_auto(
    '{sql_path(S1)}',
    delim='\\t',
    header=true
)
""")

s1_count = con.execute(
    "SELECT COUNT(*) FROM s1"
).fetchone()[0]

print(f"  Source 1 rows: {s1_count:,}")


# ============================================================
# 2. LOAD SOURCE 2
# ============================================================

print("\n[2/8] Loading Source 2...")

con.execute(f"""
CREATE OR REPLACE TABLE s2 AS
SELECT
    entity_id,
    business_name,
    business_address,
    country,
    trim({NORMALIZE}) AS name_normalized
FROM read_csv_auto(
    '{sql_path(S2)}',
    delim='\\t',
    header=true
)
""")

s2_count = con.execute(
    "SELECT COUNT(*) FROM s2"
).fetchone()[0]

print(f"  Source 2 rows: {s2_count:,}")


# ============================================================
# 3. LOAD SOURCE 3
# ============================================================

print("\n[3/8] Loading Source 3...")

con.execute(f"""
CREATE OR REPLACE TABLE s3 AS
SELECT
    entity_id,
    business_name,
    business_address,
    country,
    trim({NORMALIZE}) AS name_normalized
FROM read_csv_auto(
    '{sql_path(S3)}',
    delim='\\t',
    header=true
)
""")

s3_count = con.execute(
    "SELECT COUNT(*) FROM s3"
).fetchone()[0]

print(f"  Source 3 rows: {s3_count:,}")


# ============================================================
# 4. CREATE TOKEN INDEXES
# ============================================================

print("\n[4/8] Creating selective token indexes...")


# ------------------------------------------------------------
# S2 tokens
# ------------------------------------------------------------

print("  Creating Source 2 tokens...")

con.execute(f"""
CREATE OR REPLACE TABLE s2_tokens AS
WITH tokens AS (
    SELECT
        entity_id,
        country,
        unnest(string_split(name_normalized, ' '))
        AS block_token
    FROM s2
)
SELECT DISTINCT
    entity_id,
    country,
    block_token
FROM tokens
WHERE length(block_token) >= 3
  AND block_token NOT IN ({COMMON_SQL})
  AND block_token <> ''
""")


# ------------------------------------------------------------
# S3 tokens
# ------------------------------------------------------------

print("  Creating Source 3 tokens...")

con.execute(f"""
CREATE OR REPLACE TABLE s3_tokens AS
WITH tokens AS (
    SELECT
        entity_id,
        country,
        unnest(string_split(name_normalized, ' '))
        AS block_token
    FROM s3
)
SELECT DISTINCT
    entity_id,
    country,
    block_token
FROM tokens
WHERE length(block_token) >= 3
  AND block_token NOT IN ({COMMON_SQL})
  AND block_token <> ''
""")


# ------------------------------------------------------------
# S1 tokens
# ------------------------------------------------------------

print("  Creating Source 1 tokens...")

con.execute(f"""
CREATE OR REPLACE TABLE s1_tokens AS
WITH tokens AS (
    SELECT
        entity_id,
        country,
        unnest(string_split(name_normalized, ' '))
        AS block_token
    FROM s1
)
SELECT DISTINCT
    entity_id,
    country,
    block_token
FROM tokens
WHERE length(block_token) >= 3
  AND block_token NOT IN ({COMMON_SQL})
  AND block_token <> ''
""")


# ============================================================
# 5. BUILD RARE TOKEN BLOCKS
# ============================================================

print("\n[5/8] Selecting rare blocking tokens...")


# Much tighter than the previous 2,000 limit.
MAX_TOKEN_FREQUENCY = 200


# ------------------------------------------------------------
# S2 token frequencies
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE s2_token_frequency AS
SELECT
    country,
    block_token,
    COUNT(*) AS token_frequency
FROM s2_tokens
GROUP BY country, block_token
""")


# ------------------------------------------------------------
# S3 token frequencies
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE s3_token_frequency AS
SELECT
    country,
    block_token,
    COUNT(*) AS token_frequency
FROM s3_tokens
GROUP BY country, block_token
""")


# ------------------------------------------------------------
# For each S1 entity, select ONLY its 2 rarest useful
# tokens according to S2 frequencies.
# ------------------------------------------------------------

print("  Selecting two rarest S1 tokens for S2...")


con.execute(f"""
CREATE OR REPLACE TABLE s1_s2_blocks AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        s1.block_token,
        f.token_frequency,

        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY
                f.token_frequency ASC,
                s1.block_token ASC
        ) AS token_rank

    FROM s1_tokens s1

    INNER JOIN s2_token_frequency f
      ON s1.country = f.country
     AND s1.block_token = f.block_token

    WHERE f.token_frequency <= {MAX_TOKEN_FREQUENCY}
)

SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE token_rank <= 2
""")


# ------------------------------------------------------------
# For each S1 entity, select ONLY its 2 rarest useful
# tokens according to S3 frequencies.
# ------------------------------------------------------------

print("  Selecting two rarest S1 tokens for S3...")


con.execute(f"""
CREATE OR REPLACE TABLE s1_s3_blocks AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        s1.block_token,
        f.token_frequency,

        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY
                f.token_frequency ASC,
                s1.block_token ASC
        ) AS token_rank

    FROM s1_tokens s1

    INNER JOIN s3_token_frequency f
      ON s1.country = f.country
     AND s1.block_token = f.block_token

    WHERE f.token_frequency <= {MAX_TOKEN_FREQUENCY}
)

SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE token_rank <= 2
""")


# ============================================================
# EXACT NORMALIZED NAME BLOCK
# ============================================================

print("  Creating exact-name block...")


# Exact full normalized name can recover very strong matches
# without using token joins.

EXACT_NAME_LIMIT = 100


con.execute("""
CREATE OR REPLACE TABLE s2_name_frequency AS
SELECT
    country,
    name_normalized,
    COUNT(*) AS name_frequency
FROM s2
WHERE name_normalized <> ''
GROUP BY country, name_normalized
""")


con.execute("""
CREATE OR REPLACE TABLE s3_name_frequency AS
SELECT
    country,
    name_normalized,
    COUNT(*) AS name_frequency
FROM s3
WHERE name_normalized <> ''
GROUP BY country, name_normalized
""")


# ============================================================
# 6. GENERATE CANDIDATES
# ============================================================

print("\n[6/8] Generating candidates...")


# ------------------------------------------------------------
# S1 -> S2 using rare tokens
# ------------------------------------------------------------

print("\n  S1 -> S2 rare-token candidates...")


con.execute("""
CREATE OR REPLACE TABLE candidates_s2_token AS
SELECT DISTINCT
    b.source1_id,
    s2.entity_id AS candidate_id,
    'S2' AS source
FROM s1_s2_blocks b
JOIN s2_tokens s2
  ON b.country = s2.country
 AND b.block_token = s2.block_token
""")


s2_token_count = con.execute(
    "SELECT COUNT(*) FROM candidates_s2_token"
).fetchone()[0]

print(
    f"  S2 rare-token candidates: "
    f"{s2_token_count:,}"
)


# ------------------------------------------------------------
# S1 -> S2 exact names
# ------------------------------------------------------------

print("  S1 -> S2 exact-name candidates...")


con.execute(f"""
CREATE OR REPLACE TABLE candidates_s2_exact AS
SELECT DISTINCT
    s1.entity_id AS source1_id,
    s2.entity_id AS candidate_id,
    'S2' AS source
FROM s1 s1
JOIN s2 s2
  ON s1.country = s2.country
 AND s1.name_normalized = s2.name_normalized
JOIN s2_name_frequency f
  ON s2.country = f.country
 AND s2.name_normalized = f.name_normalized
WHERE s1.name_normalized <> ''
  AND f.name_frequency <= {EXACT_NAME_LIMIT}
""")


# ------------------------------------------------------------
# Combine S2
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE candidates_s2 AS
SELECT DISTINCT
    source1_id,
    candidate_id,
    source
FROM (
    SELECT *
    FROM candidates_s2_token

    UNION ALL

    SELECT *
    FROM candidates_s2_exact
)
""")


s2_count = con.execute(
    "SELECT COUNT(*) FROM candidates_s2"
).fetchone()[0]

print(f"  TOTAL S2 candidates: {s2_count:,}")


# ------------------------------------------------------------
# S1 -> S3 rare tokens
# ------------------------------------------------------------

print("\n  S1 -> S3 rare-token candidates...")


con.execute("""
CREATE OR REPLACE TABLE candidates_s3_token AS
SELECT DISTINCT
    b.source1_id,
    s3.entity_id AS candidate_id,
    'S3' AS source
FROM s1_s3_blocks b
JOIN s3_tokens s3
  ON b.country = s3.country
 AND b.block_token = s3.block_token
""")


s3_token_count = con.execute(
    "SELECT COUNT(*) FROM candidates_s3_token"
).fetchone()[0]

print(
    f"  S3 rare-token candidates: "
    f"{s3_token_count:,}"
)


# ------------------------------------------------------------
# S1 -> S3 exact names
# ------------------------------------------------------------

print("  S1 -> S3 exact-name candidates...")


con.execute(f"""
CREATE OR REPLACE TABLE candidates_s3_exact AS
SELECT DISTINCT
    s1.entity_id AS source1_id,
    s3.entity_id AS candidate_id,
    'S3' AS source
FROM s1 s1
JOIN s3 s3
  ON s1.country = s3.country
 AND s1.name_normalized = s3.name_normalized
JOIN s3_name_frequency f
  ON s3.country = f.country
 AND s3.name_normalized = f.name_normalized
WHERE s1.name_normalized <> ''
  AND f.name_frequency <= {EXACT_NAME_LIMIT}
""")


# ------------------------------------------------------------
# Combine S3
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE candidates_s3 AS
SELECT DISTINCT
    source1_id,
    candidate_id,
    source
FROM (
    SELECT *
    FROM candidates_s3_token

    UNION ALL

    SELECT *
    FROM candidates_s3_exact
)
""")


s3_count = con.execute(
    "SELECT COUNT(*) FROM candidates_s3"
).fetchone()[0]

print(f"  TOTAL S3 candidates: {s3_count:,}")


# ------------------------------------------------------------
# Combine everything
# ------------------------------------------------------------

print("\n  Combining S2 + S3 candidates...")


con.execute("""
CREATE OR REPLACE TABLE candidate_pairs AS
SELECT DISTINCT
    source1_id,
    candidate_id,
    source
FROM (
    SELECT *
    FROM candidates_s2

    UNION ALL

    SELECT *
    FROM candidates_s3
)
""")


candidate_count = con.execute(
    "SELECT COUNT(*) FROM candidate_pairs"
).fetchone()[0]

print(
    f"\n  TOTAL CANDIDATE PAIRS: "
    f"{candidate_count:,}"
)


# ============================================================
# 7. LOAD GROUND TRUTH + LABEL
# ============================================================

print("\n[7/8] Loading ground truth...")


con.execute(f"""
CREATE OR REPLACE TABLE ground_truth AS
SELECT
    source1_entity_id,
    matched_entity_ids
FROM read_csv_auto(
    '{sql_path(GT)}',
    delim='\\t',
    header=true
)
""")


print("  Exploding ground-truth matches...")


con.execute("""
CREATE OR REPLACE TABLE positive_pairs AS
SELECT DISTINCT
    source1_entity_id AS source1_id,
    trim(candidate_id) AS candidate_id
FROM ground_truth,
UNNEST(
    string_split(
        coalesce(matched_entity_ids, ''),
        ','
    )
) AS x(candidate_id)
WHERE trim(candidate_id) <> ''
""")


positive_count = con.execute(
    "SELECT COUNT(*) FROM positive_pairs"
).fetchone()[0]

print(
    f"  Ground-truth positive pairs: "
    f"{positive_count:,}"
)


# ------------------------------------------------------------
# Label candidates
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE candidate_pairs_labeled AS
SELECT
    c.source1_id,
    c.candidate_id,
    c.source,

    CASE
        WHEN p.candidate_id IS NOT NULL
        THEN 1
        ELSE 0
    END AS label

FROM candidate_pairs c

LEFT JOIN positive_pairs p
  ON c.source1_id = p.source1_id
 AND c.candidate_id = p.candidate_id
""")


# ============================================================
# 8. SAVE
# ============================================================

print("\n[8/8] Saving candidate pairs...")


con.execute(f"""
COPY candidate_pairs_labeled
TO '{sql_path(OUTPUT)}'
(
    FORMAT PARQUET,
    COMPRESSION ZSTD
)
""")


# ============================================================
# FINAL STATISTICS
# ============================================================

total = con.execute("""
SELECT COUNT(*)
FROM candidate_pairs_labeled
""").fetchone()[0]


positives = con.execute("""
SELECT COUNT(*)
FROM candidate_pairs_labeled
WHERE label = 1
""").fetchone()[0]


negatives = total - positives


print("\n")
print("=" * 60)
print("CANDIDATE GENERATION V2 FINISHED ❤️")
print("=" * 60)

print(f"Total candidates : {total:,}")
print(f"Positive pairs   : {positives:,}")
print(f"Negative pairs   : {negatives:,}")

if total > 0:
    print(
        f"Positive rate    : "
        f"{positives / total:.6%}"
    )

print("\nOutput:")
print(OUTPUT)

print("\nDONE!")


con.close()