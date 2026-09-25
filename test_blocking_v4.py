import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")

# ============================================================
# 1. TAKE SAME 100K S1 SAMPLE
# ============================================================

con.execute("""
CREATE OR REPLACE TABLE s1_sample AS
SELECT *
FROM s1
LIMIT 100000
""")

print("S1 sample:", con.execute("SELECT COUNT(*) FROM s1_sample").fetchone()[0])


# ============================================================
# 2. EXACT NORMALIZED NAME BLOCK
# ============================================================

print("\n[1/4] Exact normalized-name blocking...")

con.execute("""
CREATE OR REPLACE TABLE s2_name_freq_v4 AS
SELECT
    country,
    name_normalized,
    COUNT(*) AS freq
FROM s2
WHERE name_normalized IS NOT NULL
  AND name_normalized <> ''
GROUP BY country, name_normalized
""")

con.execute("""
CREATE OR REPLACE TABLE s3_name_freq_v4 AS
SELECT
    country,
    name_normalized,
    COUNT(*) AS freq
FROM s3
WHERE name_normalized IS NOT NULL
  AND name_normalized <> ''
GROUP BY country, name_normalized
""")

con.execute("""
CREATE OR REPLACE TABLE v4_exact AS

SELECT DISTINCT
    s1.entity_id AS source1_id,
    s2.entity_id AS candidate_id
FROM s1_sample s1
JOIN s2 s2
    ON s1.country = s2.country
   AND s1.name_normalized = s2.name_normalized
JOIN s2_name_freq_v4 f
    ON s2.country = f.country
   AND s2.name_normalized = f.name_normalized
WHERE s1.name_normalized <> ''
  AND f.freq <= 50

UNION

SELECT DISTINCT
    s1.entity_id AS source1_id,
    s3.entity_id AS candidate_id
FROM s1_sample s1
JOIN s3 s3
    ON s1.country = s3.country
   AND s1.name_normalized = s3.name_normalized
JOIN s3_name_freq_v4 f
    ON s3.country = f.country
   AND s3.name_normalized = f.name_normalized
WHERE s1.name_normalized <> ''
  AND f.freq <= 50
""")

print(
    "Exact-name candidates:",
    con.execute("SELECT COUNT(*) FROM v4_exact").fetchone()[0]
)


# ============================================================
# 3. RARE EXACT NAME-TOKEN BLOCK
# ============================================================

print("\n[2/4] Rare name-token blocking...")

con.execute("""
CREATE OR REPLACE TABLE s2_token_freq_v4 AS
SELECT
    country,
    block_token,
    COUNT(*) AS freq
FROM s2_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
GROUP BY country, block_token
""")

con.execute("""
CREATE OR REPLACE TABLE s3_token_freq_v4 AS
SELECT
    country,
    block_token,
    COUNT(*) AS freq
FROM s3_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
GROUP BY country, block_token
""")


# Select up to 3 rare useful tokens for every S1
con.execute("""
CREATE OR REPLACE TABLE s1_token_blocks_s2_v4 AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        t.block_token,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq, t.block_token
        ) AS rn
    FROM s1_sample s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    JOIN s2_token_freq_v4 f
        ON s1.country = f.country
       AND t.block_token = f.block_token
    WHERE LENGTH(t.block_token) >= 3
      AND f.freq <= 100
)
SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE rn <= 3
""")

con.execute("""
CREATE OR REPLACE TABLE s1_token_blocks_s3_v4 AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        t.block_token,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq, t.block_token
        ) AS rn
    FROM s1_sample s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    JOIN s3_token_freq_v4 f
        ON s1.country = f.country
       AND t.block_token = f.block_token
    WHERE LENGTH(t.block_token) >= 3
      AND f.freq <= 100
)
SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE rn <= 3
""")


con.execute("""
CREATE OR REPLACE TABLE v4_token AS

SELECT DISTINCT
    b.source1_id,
    t.entity_id AS candidate_id
FROM s1_token_blocks_s2_v4 b
JOIN s2_tokens t
    ON b.country = t.country
   AND b.block_token = t.block_token

UNION

SELECT DISTINCT
    b.source1_id,
    t.entity_id AS candidate_id
FROM s1_token_blocks_s3_v4 b
JOIN s3_tokens t
    ON b.country = t.country
   AND b.block_token = t.block_token
""")

print(
    "Token candidates:",
    con.execute("SELECT COUNT(*) FROM v4_token").fetchone()[0]
)


# ============================================================
# 4. 3-CHARACTER TOKEN PREFIX BLOCK
# ============================================================

print("\n[3/4] 3-character prefix blocking...")

con.execute("""
CREATE OR REPLACE TABLE s2_prefix_freq_v4 AS
SELECT
    country,
    SUBSTR(block_token, 1, 3) AS block_prefix,
    COUNT(*) AS freq
FROM s2_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
GROUP BY country, block_prefix
""")

con.execute("""
CREATE OR REPLACE TABLE s3_prefix_freq_v4 AS
SELECT
    country,
    SUBSTR(block_token, 1, 3) AS block_prefix,
    COUNT(*) AS freq
FROM s3_tokens
WHERE block_token IS NOT NULL
  AND LENGTH(block_token) >= 3
GROUP BY country, block_prefix
""")


con.execute("""
CREATE OR REPLACE TABLE s1_prefix_blocks_s2_v4 AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        SUBSTR(t.block_token, 1, 3) AS block_prefix,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq, block_prefix
        ) AS rn
    FROM s1_sample s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    JOIN s2_prefix_freq_v4 f
        ON s1.country = f.country
       AND SUBSTR(t.block_token, 1, 3) = f.block_prefix
    WHERE LENGTH(t.block_token) >= 3
      AND f.freq <= 100
)
SELECT
    source1_id,
    country,
    block_prefix
FROM ranked
WHERE rn <= 2
""")

con.execute("""
CREATE OR REPLACE TABLE s1_prefix_blocks_s3_v4 AS
WITH ranked AS (
    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        SUBSTR(t.block_token, 1, 3) AS block_prefix,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq, block_prefix
        ) AS rn
    FROM s1_sample s1
    JOIN s1_tokens t
        ON s1.entity_id = t.entity_id
    JOIN s3_prefix_freq_v4 f
        ON s1.country = f.country
       AND SUBSTR(t.block_token, 1, 3) = f.block_prefix
    WHERE LENGTH(t.block_token) >= 3
      AND f.freq <= 100
)
SELECT
    source1_id,
    country,
    block_prefix
FROM ranked
WHERE rn <= 2
""")


# Distinct entity-prefix combinations
con.execute("""
CREATE OR REPLACE TABLE s2_entity_prefix_v4 AS
SELECT DISTINCT
    country,
    entity_id,
    SUBSTR(block_token, 1, 3) AS block_prefix
FROM s2_tokens
WHERE LENGTH(block_token) >= 3
""")

con.execute("""
CREATE OR REPLACE TABLE s3_entity_prefix_v4 AS
SELECT DISTINCT
    country,
    entity_id,
    SUBSTR(block_token, 1, 3) AS block_prefix
FROM s3_tokens
WHERE LENGTH(block_token) >= 3
""")


con.execute("""
CREATE OR REPLACE TABLE v4_prefix AS

SELECT DISTINCT
    b.source1_id,
    p.entity_id AS candidate_id
FROM s1_prefix_blocks_s2_v4 b
JOIN s2_entity_prefix_v4 p
    ON b.country = p.country
   AND b.block_prefix = p.block_prefix

UNION

SELECT DISTINCT
    b.source1_id,
    p.entity_id AS candidate_id
FROM s1_prefix_blocks_s3_v4 b
JOIN s3_entity_prefix_v4 p
    ON b.country = p.country
   AND b.block_prefix = p.block_prefix
""")

print(
    "Prefix candidates:",
    con.execute("SELECT COUNT(*) FROM v4_prefix").fetchone()[0]
)


# ============================================================
# 5. ADDRESS NUMBER + COUNTRY BLOCK
# ============================================================

print("\n[4/4] Address-number blocking...")

con.execute("""
CREATE OR REPLACE TABLE s1_address_numbers_v4 AS
SELECT DISTINCT
    entity_id,
    country,
    UNNEST(
        REGEXP_EXTRACT_ALL(
            COALESCE(business_address, ''),
            '[0-9]{2,}'
        )
    ) AS address_number
FROM s1_sample
""")

con.execute("""
CREATE OR REPLACE TABLE s2_address_numbers_v4 AS
SELECT DISTINCT
    entity_id,
    country,
    UNNEST(
        REGEXP_EXTRACT_ALL(
            COALESCE(business_address, ''),
            '[0-9]{2,}'
        )
    ) AS address_number
FROM s2
""")

con.execute("""
CREATE OR REPLACE TABLE s3_address_numbers_v4 AS
SELECT DISTINCT
    entity_id,
    country,
    UNNEST(
        REGEXP_EXTRACT_ALL(
            COALESCE(business_address, ''),
            '[0-9]{2,}'
        )
    ) AS address_number
FROM s3
""")


con.execute("""
CREATE OR REPLACE TABLE s2_address_freq_v4 AS
SELECT
    country,
    address_number,
    COUNT(*) AS freq
FROM s2_address_numbers_v4
GROUP BY country, address_number
""")

con.execute("""
CREATE OR REPLACE TABLE s3_address_freq_v4 AS
SELECT
    country,
    address_number,
    COUNT(*) AS freq
FROM s3_address_numbers_v4
GROUP BY country, address_number
""")


con.execute("""
CREATE OR REPLACE TABLE s1_address_blocks_s2_v4 AS
WITH ranked AS (
    SELECT
        a.entity_id AS source1_id,
        a.country,
        a.address_number,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY a.entity_id
            ORDER BY f.freq, a.address_number
        ) AS rn
    FROM s1_address_numbers_v4 a
    JOIN s2_address_freq_v4 f
        ON a.country = f.country
       AND a.address_number = f.address_number
    WHERE f.freq <= 50
)
SELECT
    source1_id,
    country,
    address_number
FROM ranked
WHERE rn <= 2
""")

con.execute("""
CREATE OR REPLACE TABLE s1_address_blocks_s3_v4 AS
WITH ranked AS (
    SELECT
        a.entity_id AS source1_id,
        a.country,
        a.address_number,
        f.freq,
        ROW_NUMBER() OVER (
            PARTITION BY a.entity_id
            ORDER BY f.freq, a.address_number
        ) AS rn
    FROM s1_address_numbers_v4 a
    JOIN s3_address_freq_v4 f
        ON a.country = f.country
       AND a.address_number = f.address_number
    WHERE f.freq <= 50
)
SELECT
    source1_id,
    country,
    address_number
FROM ranked
WHERE rn <= 2
""")


con.execute("""
CREATE OR REPLACE TABLE v4_address AS

SELECT DISTINCT
    b.source1_id,
    a.entity_id AS candidate_id
FROM s1_address_blocks_s2_v4 b
JOIN s2_address_numbers_v4 a
    ON b.country = a.country
   AND b.address_number = a.address_number

UNION

SELECT DISTINCT
    b.source1_id,
    a.entity_id AS candidate_id
FROM s1_address_blocks_s3_v4 b
JOIN s3_address_numbers_v4 a
    ON b.country = a.country
   AND b.address_number = a.address_number
""")

print(
    "Address candidates:",
    con.execute("SELECT COUNT(*) FROM v4_address").fetchone()[0]
)


# ============================================================
# 6. UNION ALL BLOCKING PASSES
# ============================================================

print("\nCombining all blocking passes...")

con.execute("""
CREATE OR REPLACE TABLE v4_candidates AS

SELECT source1_id, candidate_id
FROM v4_exact

UNION

SELECT source1_id, candidate_id
FROM v4_token

UNION

SELECT source1_id, candidate_id
FROM v4_prefix

UNION

SELECT source1_id, candidate_id
FROM v4_address
""")

total_candidates = con.execute(
    "SELECT COUNT(*) FROM v4_candidates"
).fetchone()[0]

print("TOTAL V4 CANDIDATES:", total_candidates)


# ============================================================
# 7. LOAD GROUND TRUTH
# ============================================================

print("\nLoading ground truth...")

con.execute("""
CREATE OR REPLACE TABLE v4_true_pairs AS
SELECT DISTINCT
    source1_entity_id AS source1_id,
    UNNEST(STRING_SPLIT(matched_entity_ids, ',')) AS candidate_id
FROM ground_truth
WHERE matched_entity_ids IS NOT NULL
  AND matched_entity_ids <> ''
  AND source1_entity_id IN (
      SELECT entity_id FROM s1_sample
  )
""")

true_pairs = con.execute(
    "SELECT COUNT(*) FROM v4_true_pairs"
).fetchone()[0]

print("TRUE PAIRS IN SAMPLE:", true_pairs)


# ============================================================
# 8. MEASURE RECALL
# ============================================================

captured = con.execute("""
SELECT COUNT(*)
FROM v4_true_pairs t
JOIN v4_candidates c
    ON t.source1_id = c.source1_id
   AND t.candidate_id = c.candidate_id
""").fetchone()[0]

recall = captured / true_pairs if true_pairs else 0

print("\n========================================")
print("V4 BLOCKING RESULTS")
print("========================================")
print("S1 sample:       ", 100000)
print("True pairs:       ", true_pairs)
print("Candidates:       ", total_candidates)
print("Captured:         ", captured)
print("Candidate recall: ", round(recall * 100, 2), "%")
print("========================================")


# ============================================================
# 9. RECALL BY BLOCKING PASS
# ============================================================

print("\nRecall contribution by individual block:")

for name in ["v4_exact", "v4_token", "v4_prefix", "v4_address"]:
    count = con.execute(f"""
        SELECT COUNT(*)
        FROM v4_true_pairs t
        JOIN {name} c
            ON t.source1_id = c.source1_id
           AND t.candidate_id = c.candidate_id
    """).fetchone()[0]

    block_recall = count / true_pairs if true_pairs else 0

    print(
        f"{name:12s}: "
        f"{count:8d} captured | "
        f"{block_recall * 100:6.2f}% recall"
    )

print("\nDONE.")