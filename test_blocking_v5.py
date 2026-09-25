import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")


# ============================================================
# 1. SAME 100K S1 SAMPLE
# ============================================================

con.execute("""
CREATE OR REPLACE TABLE s1_sample_v5 AS
SELECT *
FROM s1
LIMIT 100000
""")

print(
    "S1 sample:",
    con.execute("SELECT COUNT(*) FROM s1_sample_v5").fetchone()[0]
)


# ============================================================
# 2. REUSE V4 CANDIDATES
# ============================================================

print("\n[1/4] Reusing V4 candidates...")

con.execute("""
CREATE OR REPLACE TABLE v5_v4 AS
SELECT source1_id, candidate_id
FROM v4_candidates
""")

print(
    "V4 candidates:",
    con.execute("SELECT COUNT(*) FROM v5_v4").fetchone()[0]
)


# ============================================================
# 3. CHARACTER PREFIX BLOCK
# ============================================================

print("\n[2/4] Character-prefix blocking...")


# Create distinct entity-level 2/3 character prefixes
con.execute("""
CREATE OR REPLACE TABLE s2_charprefix_v5 AS
SELECT DISTINCT
    country,
    entity_id,
    SUBSTR(block_token, 1, 2) AS prefix2,
    SUBSTR(block_token, 1, 3) AS prefix3
FROM s2_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
""")

con.execute("""
CREATE OR REPLACE TABLE s3_charprefix_v5 AS
SELECT DISTINCT
    country,
    entity_id,
    SUBSTR(block_token, 1, 2) AS prefix2,
    SUBSTR(block_token, 1, 3) AS prefix3
FROM s3_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
""")


# Frequency tables for 3-char prefixes
con.execute("""
CREATE OR REPLACE TABLE s2_prefix3_freq_v5 AS
SELECT
    country,
    prefix3,
    COUNT(*) AS freq
FROM s2_charprefix_v5
GROUP BY country, prefix3
""")

con.execute("""
CREATE OR REPLACE TABLE s3_prefix3_freq_v5 AS
SELECT
    country,
    prefix3,
    COUNT(*) AS freq
FROM s3_charprefix_v5
GROUP BY country, prefix3
""")


# Pick rare prefixes for each S1
con.execute("""
CREATE OR REPLACE TABLE s1_prefix3_v5 AS
WITH tokens AS (
    SELECT DISTINCT
        s1.entity_id AS source1_id,
        s1.country,
        SUBSTR(t.block_token, 1, 3) AS prefix3
    FROM s1_sample_v5 s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    WHERE LENGTH(t.block_token) >= 3
),
ranked AS (
    SELECT
        t.source1_id,
        t.country,
        t.prefix3,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY t.source1_id
            ORDER BY f.freq, t.prefix3
        ) AS rn
    FROM tokens t
    JOIN s2_prefix3_freq_v5 f
        ON t.country = f.country
       AND t.prefix3 = f.prefix3
    WHERE f.freq <= 100
)
SELECT
    source1_id,
    country,
    prefix3
FROM ranked
WHERE rn <= 2
""")


con.execute("""
CREATE OR REPLACE TABLE v5_charprefix AS

SELECT DISTINCT
    b.source1_id,
    p.entity_id AS candidate_id
FROM s1_prefix3_v5 b
JOIN s2_charprefix_v5 p
    ON b.country = p.country
   AND b.prefix3 = p.prefix3

UNION

SELECT DISTINCT
    b.source1_id,
    p.entity_id AS candidate_id
FROM s1_prefix3_v5 b
JOIN s3_charprefix_v5 p
    ON b.country = p.country
   AND b.prefix3 = p.prefix3
""")

print(
    "Character-prefix candidates:",
    con.execute("SELECT COUNT(*) FROM v5_charprefix").fetchone()[0]
)


# ============================================================
# 4. FIRST + LAST TOKEN BLOCK
# ============================================================

print("\n[3/4] First/last-token blocking...")


# Create first and last useful token for S1
con.execute("""
CREATE OR REPLACE TABLE s1_firstlast_v5 AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        t.block_token,
        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY t.block_token
        ) AS rn_first
    FROM s1_sample_v5 s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    WHERE LENGTH(t.block_token) >= 3
),
counts AS (
    SELECT
        source1_id,
        COUNT(*) AS token_count
    FROM ranked
    GROUP BY source1_id
)
SELECT
    r.source1_id,
    r.country,
    MIN(CASE WHEN r.rn_first = 1 THEN r.block_token END) AS first_token,
    MAX(r.block_token) AS last_token
FROM ranked r
GROUP BY
    r.source1_id,
    r.country
""")


# Entity-level first/last tokens for S2
con.execute("""
CREATE OR REPLACE TABLE s2_firstlast_v5 AS
WITH ordered AS (
    SELECT
        entity_id,
        country,
        block_token,
        ROW_NUMBER() OVER (
            PARTITION BY entity_id
            ORDER BY block_token
        ) AS rn
    FROM s2_tokens
    WHERE LENGTH(block_token) >= 3
)
SELECT
    entity_id,
    country,
    MIN(CASE WHEN rn = 1 THEN block_token END) AS first_token,
    MAX(block_token) AS last_token
FROM ordered
GROUP BY entity_id, country
""")


# Entity-level first/last tokens for S3
con.execute("""
CREATE OR REPLACE TABLE s3_firstlast_v5 AS
WITH ordered AS (
    SELECT
        entity_id,
        country,
        block_token,
        ROW_NUMBER() OVER (
            PARTITION BY entity_id
            ORDER BY block_token
        ) AS rn
    FROM s3_tokens
    WHERE LENGTH(block_token) >= 3
)
SELECT
    entity_id,
    country,
    MIN(CASE WHEN rn = 1 THEN block_token END) AS first_token,
    MAX(block_token) AS last_token
FROM ordered
GROUP BY entity_id, country
""")


# First/last combination
con.execute("""
CREATE OR REPLACE TABLE v5_firstlast AS

SELECT DISTINCT
    s1.source1_id,
    s2.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s2_firstlast_v5 s2
    ON s1.country = s2.country
   AND s1.first_token = s2.first_token
   AND s1.last_token = s2.last_token
WHERE s1.first_token IS NOT NULL
  AND s1.last_token IS NOT NULL
  AND s2.first_token IS NOT NULL
  AND s2.last_token IS NOT NULL

UNION

SELECT DISTINCT
    s1.source1_id,
    s3.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s3_firstlast_v5 s3
    ON s1.country = s3.country
   AND s1.first_token = s3.first_token
   AND s1.last_token = s3.last_token
WHERE s1.first_token IS NOT NULL
  AND s1.last_token IS NOT NULL
  AND s3.first_token IS NOT NULL
  AND s3.last_token IS NOT NULL
""")

print(
    "First/last-token candidates:",
    con.execute("SELECT COUNT(*) FROM v5_firstlast").fetchone()[0]
)


# ============================================================
# 5. ADDRESS STREET-TEXT PREFIX
# ============================================================

print("\n[4/4] Address text-prefix blocking...")


# Use first 10 normalized address characters.
# This is deliberately capped through frequency filtering.

con.execute("""
CREATE OR REPLACE TABLE s2_address_prefix_v5 AS
SELECT DISTINCT
    entity_id,
    country,
    SUBSTR(
        REGEXP_REPLACE(
            LOWER(COALESCE(business_address, '')),
            '[^a-z0-9 ]',
            ''
        ),
        1,
        10
    ) AS address_prefix
FROM s2
WHERE business_address IS NOT NULL
""")


con.execute("""
CREATE OR REPLACE TABLE s3_address_prefix_v5 AS
SELECT DISTINCT
    entity_id,
    country,
    SUBSTR(
        REGEXP_REPLACE(
            LOWER(COALESCE(business_address, '')),
            '[^a-z0-9 ]',
            ''
        ),
        1,
        10
    ) AS address_prefix
FROM s3
WHERE business_address IS NOT NULL
""")


con.execute("""
CREATE OR REPLACE TABLE s2_addrprefix_freq_v5 AS
SELECT
    country,
    address_prefix,
    COUNT(*) AS freq
FROM s2_address_prefix_v5
WHERE address_prefix <> ''
GROUP BY country, address_prefix
""")


con.execute("""
CREATE OR REPLACE TABLE s3_addrprefix_freq_v5 AS
SELECT
    country,
    address_prefix,
    COUNT(*) AS freq
FROM s3_address_prefix_v5
WHERE address_prefix <> ''
GROUP BY country, address_prefix
""")


con.execute("""
CREATE OR REPLACE TABLE s1_address_prefix_v5 AS
SELECT
    entity_id AS source1_id,
    country,
    SUBSTR(
        REGEXP_REPLACE(
            LOWER(COALESCE(business_address, '')),
            '[^a-z0-9 ]',
            ''
        ),
        1,
        10
    ) AS address_prefix
FROM s1_sample_v5
WHERE business_address IS NOT NULL
""")


con.execute("""
CREATE OR REPLACE TABLE v5_address_prefix AS

SELECT DISTINCT
    s1.source1_id,
    s2.entity_id AS candidate_id
FROM s1_address_prefix_v5 s1
JOIN s2_address_prefix_v5 s2
    ON s1.country = s2.country
   AND s1.address_prefix = s2.address_prefix
JOIN s2_addrprefix_freq_v5 f
    ON s2.country = f.country
   AND s2.address_prefix = f.address_prefix
WHERE s1.address_prefix <> ''
  AND f.freq <= 50

UNION

SELECT DISTINCT
    s1.source1_id,
    s3.entity_id AS candidate_id
FROM s1_address_prefix_v5 s1
JOIN s3_address_prefix_v5 s3
    ON s1.country = s3.country
   AND s1.address_prefix = s3.address_prefix
JOIN s3_addrprefix_freq_v5 f
    ON s3.country = f.country
   AND s3.address_prefix = f.address_prefix
WHERE s1.address_prefix <> ''
  AND f.freq <= 50
""")

print(
    "Address-prefix candidates:",
    con.execute("SELECT COUNT(*) FROM v5_address_prefix").fetchone()[0]
)


# ============================================================
# 6. COMBINE V4 + V5 BLOCKS
# ============================================================

print("\nCombining V5 blocking passes...")

con.execute("""
CREATE OR REPLACE TABLE v5_candidates AS

SELECT source1_id, candidate_id
FROM v5_v4

UNION

SELECT source1_id, candidate_id
FROM v5_charprefix

UNION

SELECT source1_id, candidate_id
FROM v5_firstlast

UNION

SELECT source1_id, candidate_id
FROM v5_address_prefix
""")

total_candidates = con.execute(
    "SELECT COUNT(*) FROM v5_candidates"
).fetchone()[0]

print("TOTAL V5 CANDIDATES:", total_candidates)


# ============================================================
# 7. GROUND TRUTH
# ============================================================

print("\nLoading ground truth...")

con.execute("""
CREATE OR REPLACE TABLE v5_true_pairs AS
SELECT DISTINCT
    source1_entity_id AS source1_id,
    UNNEST(STRING_SPLIT(matched_entity_ids, ',')) AS candidate_id
FROM ground_truth
WHERE matched_entity_ids IS NOT NULL
  AND matched_entity_ids <> ''
  AND source1_entity_id IN (
      SELECT entity_id
      FROM s1_sample_v5
  )
""")

true_pairs = con.execute(
    "SELECT COUNT(*) FROM v5_true_pairs"
).fetchone()[0]

print("TRUE PAIRS IN SAMPLE:", true_pairs)


# ============================================================
# 8. TOTAL RECALL
# ============================================================

captured = con.execute("""
SELECT COUNT(*)
FROM v5_true_pairs t
JOIN v5_candidates c
    ON t.source1_id = c.source1_id
   AND t.candidate_id = c.candidate_id
""").fetchone()[0]

recall = captured / true_pairs if true_pairs else 0


print("\n========================================")
print("V5 BLOCKING RESULTS")
print("========================================")
print("S1 sample:        ", 100000)
print("True pairs:        ", true_pairs)
print("Candidates:        ", total_candidates)
print("Captured:          ", captured)
print("Candidate recall:  ", round(recall * 100, 2), "%")
print("========================================")


# ============================================================
# 9. INDIVIDUAL NEW BLOCK CONTRIBUTION
# ============================================================

print("\nNew-block contribution:")

for name in [
    "v5_charprefix",
    "v5_firstlast",
    "v5_address_prefix"
]:

    count = con.execute(f"""
        SELECT COUNT(*)
        FROM v5_true_pairs t
        JOIN {name} c
            ON t.source1_id = c.source1_id
           AND t.candidate_id = c.candidate_id
    """).fetchone()[0]

    block_recall = count / true_pairs if true_pairs else 0

    print(
        f"{name:20s}: "
        f"{count:8d} captured | "
        f"{block_recall * 100:6.2f}% recall"
    )


print("\nDONE.")