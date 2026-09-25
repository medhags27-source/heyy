import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")

# ============================================================
# 1. START WITH V4
# ============================================================

print("\n[1/3] Loading V4 candidates...")

con.execute("""
CREATE OR REPLACE TABLE v7_base AS
SELECT source1_id, candidate_id
FROM v4_candidates
""")

print(
    "V4 candidates:",
    con.execute("SELECT COUNT(*) FROM v7_base").fetchone()[0]
)


# ============================================================
# 2. FIRST + LAST TOKEN, FREQUENCY <= 50
# ============================================================

print("\n[2/3] First/last-token blocking, frequency <= 50...")

con.execute("""
CREATE OR REPLACE TABLE s2_firstlast_freq_v7 AS
SELECT
    country,
    first_token,
    last_token,
    COUNT(*) AS freq
FROM s2_firstlast_v5
WHERE first_token IS NOT NULL
  AND last_token IS NOT NULL
  AND first_token <> ''
  AND last_token <> ''
GROUP BY country, first_token, last_token
""")

con.execute("""
CREATE OR REPLACE TABLE s3_firstlast_freq_v7 AS
SELECT
    country,
    first_token,
    last_token,
    COUNT(*) AS freq
FROM s3_firstlast_v5
WHERE first_token IS NOT NULL
  AND last_token IS NOT NULL
  AND first_token <> ''
  AND last_token <> ''
GROUP BY country, first_token, last_token
""")

con.execute("""
CREATE OR REPLACE TABLE v7_firstlast AS

SELECT DISTINCT
    s1.source1_id,
    s2.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s2_firstlast_v5 s2
    ON s1.country = s2.country
   AND s1.first_token = s2.first_token
   AND s1.last_token = s2.last_token
JOIN s2_firstlast_freq_v7 f
    ON s2.country = f.country
   AND s2.first_token = f.first_token
   AND s2.last_token = f.last_token
WHERE f.freq <= 50

UNION

SELECT DISTINCT
    s1.source1_id,
    s3.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s3_firstlast_v5 s3
    ON s1.country = s3.country
   AND s1.first_token = s3.first_token
   AND s1.last_token = s3.last_token
JOIN s3_firstlast_freq_v7 f
    ON s3.country = f.country
   AND s3.first_token = f.first_token
   AND s3.last_token = f.last_token
WHERE f.freq <= 50
""")

print(
    "First/last candidates:",
    con.execute("SELECT COUNT(*) FROM v7_firstlast").fetchone()[0]
)


# ============================================================
# 3. KEEP V6 ADDRESS PREFIX <= 25
# ============================================================

print("\n[3/3] Keeping frequency-capped address prefix...")

con.execute("""
CREATE OR REPLACE TABLE v7_address AS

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
  AND f.freq <= 25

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
  AND f.freq <= 25
""")

print(
    "Address candidates:",
    con.execute("SELECT COUNT(*) FROM v7_address").fetchone()[0]
)


# ============================================================
# 4. COMBINE
# ============================================================

print("\nCombining V7...")

con.execute("""
CREATE OR REPLACE TABLE v7_candidates AS

SELECT source1_id, candidate_id
FROM v7_base

UNION

SELECT source1_id, candidate_id
FROM v7_firstlast

UNION

SELECT source1_id, candidate_id
FROM v7_address
""")

total_candidates = con.execute(
    "SELECT COUNT(*) FROM v7_candidates"
).fetchone()[0]

print("TOTAL V7 CANDIDATES:", total_candidates)


# ============================================================
# 5. GROUND TRUTH
# ============================================================

print("\nLoading ground truth...")

con.execute("""
CREATE OR REPLACE TABLE v7_true_pairs AS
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
    "SELECT COUNT(*) FROM v7_true_pairs"
).fetchone()[0]

print("TRUE PAIRS IN SAMPLE:", true_pairs)


# ============================================================
# 6. RECALL
# ============================================================

captured = con.execute("""
SELECT COUNT(*)
FROM v7_true_pairs t
JOIN v7_candidates c
    ON t.source1_id = c.source1_id
   AND t.candidate_id = c.candidate_id
""").fetchone()[0]

recall = captured / true_pairs if true_pairs else 0


print("\n========================================")
print("V7 BLOCKING RESULTS")
print("========================================")
print("S1 sample:        ", 100000)
print("True pairs:        ", true_pairs)
print("Candidates:        ", total_candidates)
print("Captured:          ", captured)
print("Candidate recall:  ", round(recall * 100, 2), "%")
print("========================================")

print("\nDONE.")